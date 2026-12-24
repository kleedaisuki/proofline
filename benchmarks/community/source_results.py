"""Render direct source export results offline with the Python standard library.

Run python -m benchmarks.community.source_results from the repository root.
The Markdown and standalone SVG live next to their backing result folders.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

Record = dict[str, Any]
Lines = list[str]
MIB: int = 1 << 20
BACKENDS: tuple[str, ...] = ("auto", "torch", "inductor", "triton", "cuda")
TRAINING: str = "rematerialize/cuda"
MODELS: dict[str, str] = {"stories": "Stories260K", "mlp": "MLP"}
STUDIES: dict[str, str] = {
    "programs/summary.md": "Whole-model inference choices",
    "spatial/summary.md": "ESPCN batch and spatial tiling",
    "spatial/pools.md": "ESPCN graph-pool reservations",
    "panels/summary.md": "MLP inference panels",
    "panels/prefill/summary.md": "Stories260K prefill: where the peak stops falling",
    "decode/idle/summary.md": "Stories260K generation: requests with 32 new tokens",
    "decode/short/summary.md": "Stories260K generation: requests with two new tokens",
    "decode-precision/summary.md": "Decision margins at matching token histories",
    "decode/residency-after/residency.json": "Graph-pool residency after 100 requests",
    "decode/summary.md": "Initial generation sweep before pool reuse",
    "train-early/summary.md": "Measured whole-step checkpoint schedules",
}


def _read(root: Path, folder: str) -> Record:
    return json.loads((root / folder / "report.json").read_text(encoding="utf-8"))


def _interval(pair: list[float]) -> str:
    return f"[{pair[0]:.3f}, {pair[1]:.3f}]"


def _timing(stats: Record, scale: int = 1) -> str:
    return (
        f"{stats['reference_us'] / scale:,.2f} → {stats['candidate_us'] / scale:,.2f} | "
        f"**{stats['paired_speedup']:.3f}×** {_interval(stats['bootstrap_95'])} | "
        f"{stats['paired_wins']}/{len(stats['pairs_us'])}"
    )


def _artifacts(folder: str, verified: bool) -> str:
    status: str = "patch ✓" if verified else "patch (unverified)"
    return (
        f"[project]({folder}/project/) · [{status}]({folder}/optimized.patch) "
        f"· [plan]({folder}/plan.json)"
    )


def _dispatch(record: Record, backend: str) -> str:
    # A sidecar may be present but always execute its Python reference.
    # These are host observations, distinct from captured kernel node counts.
    counts: Counter[str] = Counter()
    for module in record.values():
        for site in module.values():
            counts.update(site["counts"])
    paths: tuple[str, ...] = (
        ("cuda:", "triton:") if backend == "auto" else (backend + ":",)
    )
    hits: int = sum(n for k, n in counts.items() if k.startswith(paths))
    other: str = ", ".join(
        f"{name} {n:,}"
        for name, n in sorted(counts.items())
        if not name.startswith(paths)
    )
    if not counts:
        return "no helper calls"
    label: str = "mixed" if hits and other else "helper" if hits else "reference only"
    return f"{label}: {hits:,}/{counts.total():,}" + (f"; {other}" if other else "")


def _models(root: Path, backend: str, doc: Record) -> Lines:
    folder: str = f"deployed/{backend}"
    host: str = "compiled" if doc["inductor"] else "eager"
    mode: str = "compiled" if doc["inductor"] else "direct"
    explicit: bool = backend in ("triton", "cuda")
    lines: Lines = [
        f"### {backend} · {mode} host calls · [raw pairs]({folder}/report.json)",
        "",
        "| Case | Host µs | Host ratio [95%] | Wins | Replay µs | Replay ratio [95%] | Wins | Kernels |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    evidence: Lines = [
        "",
        "| Case | Input | Top-1 | Max abs | Rel. L2 | "
        + (
            "Selected implementations · dispatch evidence"
            if explicit
            else "Selected implementations"
        )
        + " | Export |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for name, row in doc["cases"].items():
        graph: Record = row["graph"]
        kernels: str = " → ".join(
            str(item["kernels"]) for item in graph.get("inventory", [])
        )
        lines.append(
            f"| {name} | {_timing(row[host])} | {_timing(graph)} | {kernels or '—'} |"
        )
        checks: list[Record] = [row["accuracy"], row["replay_accuracy"], row["reload"]]
        top: str = "—"
        if "predictions" in checks[0]:
            # Reload uses a single batch; the first two cover the entire input set.
            matches: int = min(r["top1_matches"] for r in checks[:2])
            top = f"{matches}/{checks[0]['predictions']}"
        shape: str = "×".join(map(str, row["input"]))
        plan: Record = json.loads(
            (root / folder / name / "plan.json").read_text(encoding="utf-8")
        )["deployment"]
        selections: list[str] = list(
            dict.fromkeys(
                d["selected"] for d in plan["decisions"] if d["selected"] != "original"
            )
        )
        if plan.get("replay_entries"):
            selections.append("native replay eligible")
        details: str = ", ".join(selections) or "unchanged control"
        if diagnostic := row.get("diagnostic"):
            observed: str = _dispatch(diagnostic["dispatch_calls"], backend)
            details += (
                f" · [host probe]({folder}/{name}/diagnostic/plan.json): {observed}"
            )
        elif row.get("dispatch_calls"):
            details += f" · inline: {_dispatch(row['dispatch_calls'], backend)}"
        elif explicit:
            details += (
                " · counters off"
                if "dispatch_diagnostics" in doc
                else " · no recorded calls"
            )
        evidence.append(
            f"| {name} | {shape} | {top} | {max(r['max_abs'] for r in checks):.3g} | "
            f"{max(r['relative_l2'] for r in checks):.3g} | {details} | "
            f"{_artifacts(f'{folder}/{name}', row['patch_matches_export'])} |"
        )
    return [*lines, *evidence, ""]


def _allocations(programs: dict[str, Record]) -> Lines:
    lines: Lines = [
        "## Inference · time and whole-forward allocation",
        "",
        (
            "The cold planner only sees the workload and device profile. Each plan is then "
            "run on the GPU. Peak includes persistent snapshots and the live output, measured "
            "relative to a warmed post-load baseline with the input and model resident. "
            "First is the first forward after reload. The other size columns refer to "
            "three independent steady-state forwards. All sizes are KiB. "
            "A 1 MiB regional budget is distinct from this whole-model measurement."
        ),
        "",
        "| Model | Policy · plan | Graph µs | Paired speed | Reference peak | First | Persistent | Warm temporary | Output | Inclusive peak | Three equal readings |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for model in programs["auto"]["cases"]:
        for key, title in (
            ("auto", "Latency"),
            ("auto-memory", "Memory"),
            ("auto-budget", "1 MiB"),
        ):
            row: Record = programs[key]["cases"][model]
            measurements: Record = row["memory"]
            ref: Record = measurements["reference"]
            arm: Record = measurements["candidate"]
            stable: bool = ref["reproducible"] and arm["reproducible"]
            lines.append(
                f"| {model} | [{title}](deployed/{key}/{model}/plan.json) | "
                f"{row['graph']['candidate_us']:,.2f} | {row['graph']['paired_speedup']:.3f}× | "
                f"{ref['inclusive_peak_bytes'] / 1024:,.1f} | {arm['preparation_peak_bytes'] / 1024:,.1f} | "
                f"{arm['persistent_bytes'] / 1024:,.1f} | {arm['temporary_bytes'] / 1024:,.1f} | "
                f"{arm['output_bytes'] / 1024:,.1f} | **{arm['inclusive_peak_bytes'] / 1024:,.1f}** | "
                f"{'yes' if stable else 'see raw samples'} |"
            )
    return [*lines, ""]


def _probes(folder: str, doc: Record) -> Lines:
    cases: Record = doc["cases"]
    hits: int = sum(row["prediction"] == row["selected"] for row in cases.values())
    lines: Lines = [
        "## Hardware decisions · held-out forward measurements",
        "",
        (
            f"[Timing samples, dispatch and launch inventories]({folder}/report.json). "
            "These diagnostic shapes test transformations, separately from complete models. "
            "Each CUDA replay contains repeated forwards; times are normalized per forward. "
            "The compiler receives one shape's measured medians and temporary bytes, then emits "
            "new projects tested with fresh values. Identical selected implementations share a held-out run."
        ),
        "",
        (
            "Peak Δ is the warmed PyTorch CUDA allocation increase for a **single eager call**, "
            "measured separately from replay. Temp subtracts allocations retained by returned tensors. "
            "A zero means only the outputs remain at peak. Cap is a temporary-byte constraint; "
            "the budget policy minimizes latency within it. All three size columns use KiB."
        ),
        "",
        "| Shape / policy | Implementation | Median / p90 µs | Paired speed | Wins | Kernels | Peak Δ | Temp | Cap | Rel. L2 | Evidence |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    forecasts: Lines = [
        "",
        "### Cold estimates vs calibration",
        "",
        (
            f"The latency model picked the measured fastest implementation on {hits}/{len(cases)} "
            "diagnostic shapes. Estimates cover the selected **cold** implementation; "
            "the calibration column measures that same implementation. The last column "
            "lists the measured time/temporary-memory frontier in increasing storage order."
        ),
        "",
        "| Shape | Cold choice | Estimated µs / KiB | Measured µs / KiB | Cold time ÷ fastest | Pareto frontier |",
        "|---|---|---:|---:|---:|---|",
    ]
    arms_table: Lines = [
        "",
        "<details><summary>All executable alternatives · calibration data</summary>",
        "",
        (
            "The first two numeric columns are the compiler's arithmetic and logical traffic "
            "estimates (GEMM work uses FLOPs; fused functions use operation weights). "
            "The remaining columns are observed. Kernel traffic is modeled, not a DRAM counter."
        ),
        "",
        "| Shape | Program | Estimated work | Estimated KiB | Median µs | Temp KiB | Kernels | Max abs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in cases.items():
        base: str = f"{folder}/{name}"
        arms: Record = row["heldout"]["arms"]
        policies: tuple[tuple[str, str, str, str], ...] = (
            (name, "source", "original", "original"),
            ("Latency", "measured", "deployed", row["selected"]),
            ("Memory", "memory", row["memory_heldout"], row["memory_selected"]),
            ("Budget", "budget", row["budget_heldout"], row["budget_selected"]),
        )
        for label, project, arm, variant in policies:
            data: Record = arms[arm]
            memory: Record = data["memory"]
            original: bool = project == "source"
            ratio: str = "—" if original else f"{data['speedup']:.3f}×"
            wins: str = "—" if original else f"{data['wins']}/{len(data['samples_us'])}"
            cap: str = (
                f"{row['memory_budget'] / 1024:g}" if project == "budget" else "—"
            )
            profile: str = "profile" if project == "measured" else project + "-profile"
            links: str = (
                f"[input]({base}/source/model.py)"
                if original
                else f"[profile]({base}/{profile}.json) · [patch]({base}/{project}.patch) · [plan]({base}/{project}.json)"
            )
            lines.append(
                f"| {label} | [{variant}]({base}/{project}/model.py) | "
                f"{data['median_us']:,.2f} / {data['p90_us']:,.2f} | {ratio} | {wins} | "
                f"{data['kernels_per_call']:g} | {memory['increment_bytes'] / 1024:g} | "
                f"{memory['temporary_bytes'] / 1024:g} | {cap} | {data['relative_l2']:.3g} | {links} |"
            )
        prediction: str = row["prediction"]
        measured: Record = row["calibration"]["arms"][prediction]
        costs: Record = {
            v["name"]: v["cost"] for v in row["memory_cold"]["alternatives"]
        }
        for variant, data in row["calibration"]["arms"].items():
            path: str = "probe-" + variant
            if variant == "original":
                path = "source"
            elif variant == prediction:
                path = "cold"
            elif variant == "local":
                path = "local"
            estimate_pair: str = "— | —"
            if variant in costs:
                estimate_pair = f"{costs[variant]['work']:,.0f} | {costs[variant]['bytes'] / 1024:,.2f}"
            arms_table.append(
                f"| {name} | [{variant}]({base}/{path}/model.py) | {estimate_pair} | "
                f"{data['median_us']:.2f} | {data['memory']['temporary_bytes'] / 1024:g} | "
                f"{data['kernels_per_call']:g} | {data['max_abs']:.3g} |"
            )
        estimate: str = "—"
        if prediction in costs and costs[prediction].get("peak_bytes") is not None:
            cost: Record = costs[prediction]
            estimate = f"{cost['us']:.2f} / {cost['peak_bytes'] / 1024:g}"
        forecasts.append(
            f"| [{name}]({base}/cold.json) | {prediction} | {estimate} | "
            f"{measured['median_us']:.2f} / {measured['memory']['temporary_bytes'] / 1024:g} | "
            f"{row['comparison']['cold_vs_fastest_time_ratio']:.3f}× | {' → '.join(row['pareto'])} |"
        )
    return [*lines, *forecasts, *arms_table, "", "</details>", ""]


def _parity(row: Record) -> str:
    return (
        f"{row['parameter_gradients']} grads · max {max(row['max_abs'].values()):.3g} · "
        f"RNG {'equal' if row['rng_equal'] else 'differs'}"
    )


def _training(doc: Record) -> Lines:
    lines: Lines = [
        "## Training · same input shape",
        "",
        (
            f"[Step samples and parity]({TRAINING}/report.json). Each row pairs its own "
            "unmodified model with a checkpoint plan. Synchronized wall time covers forward, "
            "loss and backward. Whole-step peaks include inputs, model, outputs, gradients "
            "and replay (median of three warmed samples). Saved storage counts distinct private "
            "tensor storage retained for backward, a separate measurement."
        ),
        "",
        "| Workload | Policy | Wall ms | Paired speed [95%] | Wins | Throughput | Step peak MiB | Saved MiB | Parity | Export |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    estimates: Lines = [
        "",
        "### Planner estimates · checkpointed region only",
        "",
        (
            "The compiler's activation cap applies to estimated region bytes. "
            "The next experiment instead applies a measured whole-step cap."
        ),
        "",
        "| Workload | Policy | Activation cap MiB | Modeled peak MiB | Selected schedule |",
        "|---|---|---:|---:|---|",
    ]
    for key, row in doc["cases"].items():
        original: Record = row["variants"]["original"]
        for policy in ("memory", "budget"):
            item: Record = row["variants"][policy]
            request: Record = item["request"]
            shape: str = "×".join(
                map(str, next(iter(request["inputs"].values()))["shape"])
            )
            name: str = f"{MODELS[key]} {shape}"
            step: str = " → ".join(
                f"{v['allocated_bytes']['step_peak'] / MIB:.2f}"
                for v in (original, item)
            )
            saved: str = " → ".join(
                f"{v['saved_private_bytes'] / MIB:.2f}" for v in (original, item)
            )
            clock: Record = item["paired_wall"]
            lines.append(
                f"| {name} | {policy} | {_timing(clock, 1000)} | "
                f"{clock['reference_per_second']:,.0f} → {clock['candidate_per_second']:,.0f} {clock['unit']}/s | "
                f"{step} | {saved} | {_parity(item['parity'])} | "
                f"{_artifacts(f'{TRAINING}/{key}/{policy}', item['patch_matches_export'])} |"
            )
            budget: int | None = request["memory_budget"]
            cap: str = "—" if budget is None else f"{budget / MIB:.2f}"
            peaks: str = " → ".join(
                f"{item['alternatives'][k]['peak_bytes'] / MIB:.2f}"
                for k in ("original", item["selected"])
            )
            estimates.append(
                f"| {name} | {policy} | {cap} | {peaks} | {item['selected']} |"
            )
    return [*lines, *estimates, ""]


def _capacity(doc: Record) -> Lines:
    lines: Lines = [
        f"## Training capacity · {doc['cap_bytes'] / MIB:g} MiB measured cap",
        "",
        (
            f"[Grid, peaks and timing blocks](capacity/report.json). Each arm advances until "
            "its first over-cap size; capacity is the largest fitting point on that grid. "
            "The cap covers the maximum of three warmed whole-step allocator peaks. "
            f"Throughput compares different batch sizes at that cap using {doc['pairs']} paired "
            f"blocks of {doc['steps']} steps each. The throughput ratio is candidate ÷ original. "
            "Parity separately compares matching shapes, including gradients, updated weights and RNG."
        ),
        "",
        "| Workload | Grid step | Capacity | Growth | Throughput | Paired rate [95%] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    evidence: Lines = [
        "",
        "| Workload | Arm | Fits at | Peak MiB | First over cap | Peak MiB | Parity at fitting size | Checkpoint export |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for key, row in doc["cases"].items():
        rate: Record = row["throughput"]
        sizes: Record = row["capacity"]
        unit: str = "sequences" if key == "stories" else "rows"
        per_second: Record = rate["per_second"]
        lines.append(
            f"| {MODELS[key]} | {row['quantum']:,} | {sizes['original']:,} → {sizes['memory']:,} {unit} | "
            f"**{rate['capacity_ratio']:.2f}×** | {per_second['original']:,.0f} → "
            f"{per_second['memory']:,.0f} {rate['unit']}/s | {rate['paired_throughput_ratio']:.3f}× "
            f"{_interval(rate['throughput_ratio_95'])} |"
        )
        for arm in ("original", "memory"):
            winner: Record = next(p for p in row["grid"] if p["size"] == sizes[arm])
            stop: Record = next(
                p
                for p in row["grid"]
                if arm in p["arms"] and not p["arms"][arm]["fits"]
            )
            folder: str = f"capacity/{key}/{sizes[arm]}/memory"
            evidence.append(
                f"| {MODELS[key]} | {arm} | {sizes[arm]:,} | {winner['arms'][arm]['peak_bytes'] / MIB:.2f} | "
                f"{stop['size']:,} | {stop['arms'][arm]['peak_bytes'] / MIB:.2f} | "
                f"{_parity(row['parity'][arm])} | {_artifacts(folder, winner['export']['patch_matches_export'])} |"
            )
    return [*lines, *evidence, ""]


INK: str = "#132D45"
SOFT: str = "#50657A"
ORIGINAL: str = "#8695A8"
FAST: str = "#345AC9"
SMALL: str = "#007D70"


def _figure(folder: str, hardware: Record, capacity: Record) -> str:
    """Paired horizontal plots; each workload gets two zero-based scales."""
    svg: Lines = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            'width="1240" height="930" viewBox="0 0 1240 930" role="img" aria-labelledby="title description">'
        ),
        '<title id="title">Latency and memory in exported models</title>',
        (
            '<desc id="description">Measured inference latency and temporary storage by strategy, '
            "then training capacity and paired throughput under one allocator cap. "
            "Follow a row to inspect the corresponding program or plan.</desc>"
        ),
        (
            '<style>text {font-family: "DejaVu Sans", sans-serif; font-variant-numeric:tabular-nums}'
            "a:hover text {text-decoration:underline}</style>"
        ),
        '<rect width="1240" height="930" fill="#F2F6F9"/>',
    ]

    def text(
        x: int,
        y: int,
        value: str,
        size: int = 16,
        color: str = INK,
        bold: bool = False,
        end: bool = False,
    ) -> None:
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{"end" if end else "start"}">'
            f"{escape(value)}</text>"
        )

    def rect(
        x: int, y: int, width: float, height: int, color: str, radius: int = 6
    ) -> None:
        svg.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="{radius}" fill="{color}"/>'
        )

    def bar(x: int, y: int, width: int, fraction: float, color: str) -> None:
        rect(x, y - 11, width, 11, "#E9EFF4")
        if fraction:
            rect(x, y - 11, width * fraction, 11, color)

    text(44, 44, "PROOFLINE    /    SOURCE EXPORTS", 14, SMALL, True)
    text(1196, 44, f"{hardware['device']['gpu']}   ·   FP32", 15, SOFT, end=True)
    text(44, 91, "What changes when memory comes first?", 34, INK, True)
    text(
        44,
        125,
        "Measured inference on held-out inputs. Bars share a zero baseline and scale within each workload.",
        17,
        SOFT,
    )
    rect(32, 151, 1176, 426, "#FFFFFF", 18)
    text(56, 187, "WORKLOAD", 14, SOFT, True)
    text(312, 187, "POLICY", 14, SOFT, True)
    text(472, 187, "CUDA GRAPH TIME  /  µs", 14, SOFT, True)
    text(846, 187, "TEMPORARY PEAK  /  KiB", 14, SOFT, True)
    choices: tuple[str, ...] = (
        "tile-256x1024x64",
        "chain-1024x32x1024x16x2048x16x64",
        "tile-4096x4096x64",
    )
    for i, name in enumerate(choices):
        case: Record = hardware["cases"][name]
        title: str = (
            "Six-factor chain" if case["family"] == "chain" else "ReLU + projection"
        )
        detail: str = (
            f"{len(case['calibration']['arms'])} candidate programs"
            if case["family"] == "chain"
            else " × ".join(map(str, case["shape"]))
        )
        arms: Record = case["heldout"]["arms"]
        rows: list[tuple[str, str, str, str]] = [
            ("Original", "original", ORIGINAL, "source")
        ]
        if case["memory_heldout"] == "deployed":
            rows.append(("Both goals", "deployed", SMALL, "measured"))
        else:
            rows.extend(
                [
                    ("Latency", "deployed", FAST, "measured"),
                    ("Memory", case["memory_heldout"], SMALL, "memory"),
                ]
            )
        y: int = 230 + i * 122
        rect(56, y - 26, 1128, 1, "#DDE6EE", 0)
        text(56, y + 14, title, 18, INK, True)
        text(56, y + 41, detail, 15, SOFT)
        largest: float = max(arms[k]["median_us"] for _, k, _, _ in rows)
        peak: int = max(arms[k]["memory"]["temporary_bytes"] for _, k, _, _ in rows)
        for j, (label, arm, color, project) in enumerate(rows):
            entry: Record = arms[arm]
            us: float = entry["median_us"]
            storage: int = entry["memory"]["temporary_bytes"]
            pos: int = y + j * 32 + (3 - len(rows)) * 14
            svg.append(
                f'<a xlink:href="{escape(folder)}/{name}/{project}/model.py"><title>Open {escape(label)} source</title>'
            )
            text(312, pos, label, 16, SOFT if arm == "original" else color, True)
            bar(472, pos, 242, us / largest, color)
            text(808, pos, f"{us:,.2f}", 16, INK, end=True)
            bar(846, pos, 230, storage / max(peak, 1), color)
            text(1184, pos, f"{storage / 1024:,.0f}", 16, INK, end=True)
            svg.append("</a>")
    text(
        44,
        621,
        f"Training capacity under the same {capacity['cap_bytes'] / MIB:g} MiB cap",
        25,
        INK,
        True,
    )
    text(
        44,
        652,
        "Largest fitting batch on the measured grid. Throughput compares the two batch sizes at that cap.",
        16,
        SOFT,
    )
    for i, (key, case) in enumerate(capacity["cases"].items()):
        x: int = 32 + i * 598
        throughput: Record = case["throughput"]
        sizes: Record = case["capacity"]
        shape: list[int] = next(
            iter(case["grid"][0]["export"]["request"]["inputs"].values())
        )["shape"]
        unit: str = (
            f"sequences of {shape[-1]} tokens"
            if key == "stories"
            else f"rows of width {shape[-1]}"
        )
        rect(x, 676, 578, 186, "#FFFFFF", 18)
        text(x + 24, 712, MODELS[key], 20, INK, True)
        text(
            x + 554,
            712,
            f"{throughput['capacity_ratio']:.2f}× capacity",
            18,
            SMALL,
            True,
            True,
        )
        text(x + 24, 738, unit, 15, SOFT)
        for j, (arm, color) in enumerate((("original", ORIGINAL), ("memory", SMALL))):
            pos = 772 + j * 30
            svg.append(
                f'<a xlink:href="capacity/{key}/{sizes[arm]}/memory/plan.json"><title>Inspect the plan at size {sizes[arm]}</title>'
            )
            text(x + 24, pos, arm.title(), 15, SOFT if not j else SMALL, True)
            bar(x + 124, pos, 331, sizes[arm] / max(sizes.values()), color)
            text(x + 554, pos, f"{sizes[arm]:,}", 16, INK, True, True)
            svg.append("</a>")
        text(
            x + 24,
            840,
            f"Paired {throughput['unit']}/s  ·  {throughput['paired_throughput_ratio']:.3f}× original",
            16,
            SOFT,
        )
    svg.append('<a xlink:href="source-results.md">')
    text(44, 903, "Open full results and paired measurements →", 16, FAST, True)
    svg.append("</a>")
    text(
        1196,
        903,
        "Temporary peak excludes returned tensors. Training cap includes the whole step.",
        14,
        SOFT,
        end=True,
    )
    return "\n".join([*svg, "</svg>", ""])


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/community"))
    parser.add_argument(
        "--hardware",
        default="hardware-final",
        help="Hardware run folder relative to --root",
    )
    args: argparse.Namespace = parser.parse_args()
    root: Path = args.root
    sources: dict[str, Record] = {
        key: _read(root, f"deployed/{key}") for key in BACKENDS
    }
    policies: dict[str, Record] = {
        "auto": sources["auto"],
        "auto-memory": _read(root, "deployed/auto-memory"),
        "auto-budget": _read(root, "deployed/auto-budget"),
    }
    hardware: Record = _read(root, args.hardware)
    training: Record = _read(root, TRAINING)
    capacity: Record = _read(root, "capacity")
    env: Record = hardware["device"]
    studies: dict[str, str] = {
        path: label for path, label in STUDIES.items() if (root / path).is_file()
    }
    lines: Lines = [
        "# Proofline · direct source optimization",
        "",
        (
            f"{env['started_utc'][:10]} · {env['gpu']} · PyTorch {env['torch']} · "
            f"CUDA {env['cuda']} · Triton {env['triton']} · {env['dtype'].upper()}."
        ),
        "",
        "[![Observed time and allocation trade-offs](source-results.svg)](source-results.svg)",
        "",
    ]
    if studies:
        lines += [
            "## Related measurements",
            "",
            *(f"- [{label}]({path})" for path, label in studies.items()),
            "",
        ]
    lines += [
        "## Complete models · primary deployment routes",
        "",
        (
            "Each row uses matching upstream code and weights. This table records the initial "
            "single-forward runs, before the spatial tiling, row streaming and generation studies. "
            "Auto is a cold "
            "machine-based choice, with the optimizer's rates in its raw report. The PyTorch route "
            "uses named operations and the Inductor route compiles both. Each backend has its "
            "own reference measurements. The explicit-kernel probes below are separate experiments."
        ),
        "",
        (
            "Times are median µs per complete forward, original → exported. Host includes Python "
            "and synchronization, including native replay when active. The separate CUDA graph "
            "clock measures common external replay on both routes. Ratios are medians of "
            "paired original/export times with block-bootstrap 95% intervals. Wins count faster "
            "export samples. Kernels count CUDA graph nodes per forward. An unchanged control "
            "shows run-to-run variation."
        ),
        "",
        (
            "Top-1 is agreement with the original eager output over the full input set, taking "
            "the lower of host and replay counts. Errors take the worst of host, replay and reload. "
            "A patch tick records a byte-for-byte match to the exported project."
        ),
        "",
    ]
    for key, doc in sources.items():
        if key == "triton":
            lines.extend(
                [
                    "## Explicit kernel probes · requested backend vs observed execution",
                    "",
                    (
                        "A plan describes selected implementations. Host probes count helper hits / "
                        "total Python dispatches on separately instrumented copies after timing. "
                        "Older inline counts include warm-up and capture. CUDA graph replay bypasses "
                        "Python. Counters off means dispatches were not sampled."
                    ),
                    "",
                ]
            )
        lines.extend(_models(root, key, doc))
        if key == "auto":
            lines.extend(_allocations(policies))
    lines.extend(_probes(args.hardware, hardware))
    lines.extend(_training(training))
    lines.extend(_capacity(capacity))
    lines.extend(
        [
            "## Run identities",
            "",
            "| Run | Start UTC | Seed | Native extension SHA-256 prefix |",
            "|---|---|---:|---|",
        ]
    )
    runs: dict[str, Record] = {f"deployed/{k}": v for k, v in sources.items()}
    runs.update({f"deployed/{k}": v for k, v in policies.items()})
    runs.update({args.hardware: hardware, TRAINING: training, "capacity": capacity})
    for folder in studies:
        if (root / folder / "report.json").is_file():
            # CPU-only parity runs still have useful summaries, but their
            # environment records do not identify a timed CUDA run.
            study: Record = _read(root, folder)
            if not study.get("cpu", False):
                runs[folder] = study
    for folder, run in runs.items():
        metadata: Record = run.get("environment") or run["device"]
        seed: str = (
            str(run["seed"])
            if "seed" in run
            else " / ".join(
                str(next(iter(run["cases"].values()))[phase]["seed"])
                for phase in ("calibration", "heldout")
            )
        )
        lines.append(
            f"| [{folder}]({folder}/report.json) | {metadata['started_utc'][:19]} | "
            f"{seed} | {metadata['proofline_native_sha256'][:16]} |"
        )
    image: Path = root / "source-results.svg"
    report: Path = root / "source-results.md"
    image.write_text(_figure(args.hardware, hardware, capacity), encoding="utf-8")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report, image, sep="\n")


if __name__ == "__main__":
    main()
