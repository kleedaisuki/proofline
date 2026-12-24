"""Publish the dispatch comparison catalog before starting timed workers.

Start from the pinned upstream projects with --current. Historical studies
use the pre-dispatch compare_forward archive or, with --default, the saved
multiversion projects plus two demo shapes. The catalog contains sources
and identities, never timings. Measure it with dispatch_forward --catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import proofline._native
from proofline.source import Backend, Dispatch, SourceSession, compile_files

from . import deploy, fixtures, programs, run
from .dispatch_control import fingerprint, stage_control

Record = dict[str, Any]
ROOT: Path = Path("build/dispatch-bench/community")
DEFAULT_ROOT: Path = ROOT.parent / "default"
DEMO: Path = Path("build/dispatch-demo")
ARCHIVE: Path = run.OUT / "compare/forward/report.json"
ARMS: tuple[tuple[str, Backend, Dispatch], ...] = (
    ("multiversion", "auto", "multiversion"),
    ("static", "auto", "static"),
    ("combined", "inductor", "multiversion"),
)


def _checkpoint(key: str) -> Path:
    if key == "cora":
        return run.OUT / "cora-42.pt"
    if key == "mnist":
        return run.ASSETS / "mnist/best.pt"
    return run.ASSETS / fixtures.MODELS[key]["weights"]["path"]


def _artifact(original: Path, folder: Path, patch: Path, report: Record) -> Record:
    deploy._verify_patch(original, folder, patch)
    deployment: Record = report["deployment"]
    return {
        "project": str(folder),
        "patch": str(patch),
        "patch_sha256": run._digest(patch),
        "patch_matches_export": True,
        "selected": {
            entry["site"]: entry["selected"]
            for entry in deployment["decisions"]
            if entry["selected"] != "original"
        },
        "device_regions": deployment.get("device_regions", []),
    }


def _publish(
    original: Path, arm: Path, session: SourceSession, request: Record
) -> Record:
    arm.mkdir(parents=True, exist_ok=True)
    patch: Path = arm / "optimized.patch"
    project: Path = arm / "project"
    report: Record = compile_files(
        original,
        root=original,
        project_root=original,
        session=session,
        emit_source=project,
        emit_patch=patch,
        **request,
    )
    programs._write(arm / "plan.json", report)
    export: Record = _artifact(original, project, patch, report)
    return {**export, **_policy(report["deployment"])}


def _policy(deployment: Record) -> Record:
    return {
        "backend": deployment["backend"],
        "dispatch": deployment["dispatch"],
        "cuda_graphs": deployment.get("cuda_graphs"),
        "replay_entries": deployment.get("replay_entries", []),
        "instrument_dispatch": deployment["instrument_dispatch"],
        "inference": deployment["inference"],
        "frozen": deployment["frozen"],
        "target": deployment["target"],
    }


def _identify(exports: Record) -> Record:
    # Keep identical source as a noise control. A combined deployment also
    # compiles its program with Inductor, even when its source is identical.
    seen: dict[str, str] = {}
    aliases: dict[str, str] = {}
    for label, export in exports.items():
        sources: dict[str, str] = fingerprint(Path(export["project"]))
        identity: str = hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()
        ).hexdigest()
        if export.get("sources_sha256", sources) != sources:
            raise ValueError(f"{export['project']}: published Python files changed")
        export["sources_sha256"] = sources
        export["source_tree_sha256"] = identity
        canonical: str = seen.setdefault(identity, label)
        if canonical != label:
            aliases[label] = canonical
    return {
        "paths": {k: v["project"] for k, v in exports.items()},
        "exports": exports,
        "aliases": aliases,
    }


def _original(source: Path) -> Record:
    return {
        "project": str(source),
        "selected": {},
        "patch_sha256": hashlib.sha256(b"").hexdigest(),
    }


def _case(
    w: deploy.Workload,
    prior: Record,
    profile: Record,
    folder: Path,
    session: SourceSession,
) -> Record:
    case: Record = prior["cases"][w.name]
    archived: Record = case["arms"]["proofline"]["export"]
    request: Record = {"entry": deploy.ENTRIES[w.key], **w.arguments()}
    checkpoint: Path = _checkpoint(w.key)
    previous: Path = Path(archived["project"])
    old_patch: Path = Path(archived["patch"])
    if (
        archived["request"] != request
        or archived["backend"] != "auto"
        or archived["profile"] != profile
        or run._digest(checkpoint) != case["checkpoint_sha256"]
        or run._digest(old_patch) != archived["patch_sha256"]
    ):
        raise ValueError(f"{w.name}: archive and current workload differ")
    combined_profile: Record = case["arms"]["combined"]["export"]["profile"]
    exports: Record = {
        "original": _original(w.project),
        "previous": _artifact(
            w.project,
            previous,
            old_patch,
            programs._read(previous.parent / "plan.json"),
        ),
    }
    for label, backend, dispatch in ARMS:
        exports[label] = _publish(
            w.project,
            folder / label,
            session,
            {
                **request,
                "stage": "optimize",
                "semantics": "numerical",
                "inference": True,
                "frozen": True,
                "profile": combined_profile if backend == "inductor" else profile,
                "backend": backend,
                "dispatch": dispatch,
                # This study captures each forward externally in its runner.
                "cuda_graphs": False,
            },
        )
    if w.key == "stories":
        # Preserve the old executable as its own arm. The one-line stage
        # adjustment controls for hardware eligibility, not compiler identity.
        control: Path = stage_control(previous, folder / "stage1_control")
        exports["stage1_control"] = {
            "project": str(control),
            "patch": str(control / "stage-only.patch"),
            "patch_base": "previous",
            "patch_sha256": run._digest(control / "stage-only.patch"),
            "selected": exports["previous"]["selected"],
        }
    identities: Record = _identify(exports)
    if "stage1_control" in exports:
        # The original still has its project, plan, patch and checksums
        # in exports. It exceeds the GPU's shared-memory limit at launch.
        del identities["paths"]["previous"]
    return {
        "key": w.key,
        "batch": w.batch,
        "sequence": w.sequence,
        "shape": case["shape"],
        "batches": case["batches"],
        "parameters": case["parameters"],
        "input_sha256": case["input_sha256"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": case["checkpoint_sha256"],
        "request": request,
        "profile": profile,
        "combined_profile": combined_profile,
        "previous_version": prior["version"],
        "previous_native_sha256": prior["environment"]["proofline_native_sha256"],
        "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
        **identities,
    }


def _demo_case(root: Path, key: str) -> Record:
    directory: Path = root / "multiversion" / key
    old: Record = programs._read(directory / "export.json")
    request: Record = old["request"]
    shape: list[int] = next(iter(request["inputs"].values()))["shape"]
    original: Path = directory / "original"
    case: Record = {
        "key": key,
        "batch": shape[0],
        "sequence": shape[1] if key == "stories" else 0,
        "shape": shape,
        "request": request,
        "profile": request["profile"],
        "exports": {
            "original": _original(original),
            "multiversion": {
                **old,
                "project": str(directory / "optimized"),
                "patch": str(directory / "model.patch"),
            },
        },
    }
    if key == "stories":
        checkpoint: Path = _checkpoint(key)
        case["checkpoint"] = str(checkpoint)
        case["checkpoint_sha256"] = old["assets_sha256"][checkpoint.name]
    return case


def _current(keys: Sequence[str]) -> Record:
    profile: Record = programs._read(programs.PROFILE)
    return {
        w.name: {
            "key": w.key,
            "batch": w.batch,
            "sequence": w.sequence,
            "checkpoint": str(_checkpoint(w.key)),
            "request": {"entry": deploy.ENTRIES[w.key], **w.arguments()},
            "profile": profile,
            "exports": {"original": _original(w.project)},
        }
        for w in deploy._workloads(keys)
    }


def _archived_export(case: Record, source: Path) -> Record:
    published: Record = case["exports"]["multiversion"]
    old: Path = Path(published["project"])
    patch: Path = Path(published["patch"])
    if "checkpoint" in case:
        checkpoint: Path = Path(case["checkpoint"])
        if run._digest(checkpoint) != case["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint}: checkpoint changed")
    if run._digest(patch) != published["patch_sha256"]:
        raise ValueError(f"{patch}: published patch changed")
    deploy._verify_patch(source, old, patch)
    old_plan: Path = old.parent / "plan.json"
    policy: Record = (
        _policy(programs._read(old_plan)["deployment"])
        if old_plan.exists()
        else {"dispatch": "multiversion", "replay_entries": []}
    )
    return {**published, **policy, "patch_matches_export": True}


def _default_case(case: Record, folder: Path) -> Record:
    original: Record = case["exports"]["original"]
    source: Path = Path(original["project"])
    exports: Record = {"original": original}
    if "multiversion" in case["exports"]:
        exports["multiversion"] = _archived_export(case, source)
    # The archived demo prices a 32-token request. This experiment supplies
    # a single forward input and lets the compiler infer the execution policy.
    request: Record = {
        k: v
        for k, v in case["request"].items()
        if k
        not in {
            "backend",
            "dispatch",
            "decode_steps",
            "instrument_dispatch",
            "cuda_graphs",
        }
    }
    request.update(stage="optimize", profile=case["profile"])
    if case["key"] != "projection":
        request.update(semantics="numerical", inference=True, frozen=True)
    session: SourceSession = SourceSession()
    options: Record = {
        "default": {},
        "graphs_off": {"cuda_graphs": False},
        "static": {"dispatch": "static"},
    }
    for label, overrides in options.items():
        query: Record = {**request, **overrides}
        arm: Path = folder / label
        exports[label] = _publish(source, arm, session, query)
        programs._write(arm / "request.json", query)
        exports[label]["request"] = query
    metadata: tuple[str, ...] = (
        "key",
        "batch",
        "sequence",
        "shape",
        "batches",
        "parameters",
        "input_sha256",
        "checkpoint",
        "checkpoint_sha256",
        "profile",
    )
    return {
        **{k: case[k] for k in metadata if k in case},
        "request": request,
        "previous_native_sha256": case.get("proofline_native_sha256"),
        "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
        **_identify(exports),
    }


def _defaults(cases: Record, output: Path) -> None:
    catalog: Record = {}
    for name, case in cases.items():
        row: Record = _default_case(case, output / name)
        catalog[name] = row
        print(
            name,
            "default replay:",
            row["exports"]["default"]["replay_entries"],
            "identical source:",
            row["aliases"],
            flush=True,
        )
    programs._write(output / "catalog.json", catalog)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--current",
        action="store_true",
        help="publish current defaults, graphs off and static from pinned sources",
    )
    mode.add_argument(
        "--default",
        action="store_true",
        help="compare current defaults against published multiversion exports",
    )
    parser.add_argument(
        "--models", nargs="+", choices=run.MODELS, help="subset for --current"
    )
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.json")
    parser.add_argument("--demo", type=Path, default=DEMO)
    args: argparse.Namespace = parser.parse_args()
    if args.current:
        _defaults(
            _current(args.models or run.MODELS), args.output or ROOT.parent / "current"
        )
        return
    if args.models:
        parser.error("--models selects upstream projects for --current")
    if args.default:
        cases: Record = programs._read(args.catalog)
        for key in ("stories", "projection"):
            cases[key] = _demo_case(args.demo, key)
        _defaults(cases, args.output or DEFAULT_ROOT)
        return
    output: Path = args.output or ROOT
    profile: Record = programs._read(programs.PROFILE)
    prior: Record = programs._read(args.archive)
    catalog: Record = {}
    for w in deploy._workloads(run.MODELS):
        row: Record = _case(w, prior, profile, output / w.name, SourceSession())
        catalog[w.name] = row
        print(w.name, "identical source:", row["aliases"], flush=True)
    programs._write(output / "catalog.json", catalog)


if __name__ == "__main__":
    main()
