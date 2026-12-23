"""Map native rewrite and specialization decisions back to immutable source revisions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch
from torch import nn

from proofline import __version__
from proofline._utils import strict_float
from proofline.compiler.rewrite_policy import resolve_rewrite_policy
from proofline.config import effective_settings
from proofline.config.export import CHOICES
from proofline.graph.stage_checks import parse_dtype
from proofline.hardware.devices import GPU, DeviceSelection
from proofline.host.source import SourceEdits, source_encoding

from ._patch import project_root
from .capture import Captured, region_samples


@dataclass(frozen=True, slots=True)
class Options:
    target: DeviceSelection
    dtype: str
    backend: str
    mode: str
    semantics: str
    dynamic: bool
    specialize: str
    profile: Mapping[str, Any] | None
    atol: float
    rtol: float
    rewrite_policy: str
    objective: str
    memory_budget_mb: float | None

    @classmethod
    def resolve(cls, **overrides: Any) -> Options:
        settings: dict[str, Any] = effective_settings("compile")
        values: dict[str, Any] = {
            key: overrides[key] if overrides.get(key) is not None else settings.get(key)
            for key in cls.__dataclass_fields__
        }
        for key, choices in CHOICES.items():
            if values[key] not in choices:
                raise ValueError(f"{key} must be one of {choices}, got {values[key]!r}")
        if values["memory_budget_mb"] is not None:
            values["memory_budget_mb"] = strict_float(
                values["memory_budget_mb"], "memory_budget_mb", min_val=0
            )
        if values["mode"] != "training" and (
            values["memory_budget_mb"] is not None or values["objective"] != "latency"
        ):
            raise ValueError(
                "Activation budgets and memory or training-throughput objectives require training mode"
            )
        if type(values["dynamic"]) is not bool:
            raise TypeError("dynamic must be a boolean")
        if values["profile"] is not None:
            if not isinstance(values["profile"], Mapping):
                raise TypeError("profile must be a JSON object")
            values["profile"] = json.loads(
                json.dumps(dict(values["profile"]), allow_nan=False)
            )
        for key in ("atol", "rtol"):
            values[key] = strict_float(values[key], key, min_val=0.0)
        values["rewrite_policy"] = resolve_rewrite_policy(values["rewrite_policy"]).name
        gpu: str | GPU | DeviceSelection | None = overrides.get("gpu")
        try:
            values["target"] = DeviceSelection.resolve(
                settings["gpu"] if gpu is None else gpu
            )
        except KeyError as exc:
            raise ValueError(exc.args[0]) from exc
        if values["target"].count != 1:
            raise ValueError("Source compilation expects one target device")
        parse_dtype(values["dtype"])
        return cls(**values)


@dataclass(frozen=True, slots=True)
class SourceFile:
    original: str
    source: str
    helpers: dict[str, str]


@dataclass(frozen=True, slots=True)
class Compilation:
    entry: SourceFile
    dependencies: dict[Path, SourceFile]
    manifest: dict[str, Any]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _lines(original: str, current: str) -> dict[int, int]:
    """Track untouched source lines through helper insertion and prior edits."""
    if current == original:
        return {}
    matcher: SequenceMatcher[str] = SequenceMatcher(
        None,
        original.splitlines(),
        current.splitlines(),
        autojunk=False,
    )
    return {
        src + k + 1: dst + k + 1
        for src, dst, size in matcher.get_matching_blocks()
        for k in range(size)
    }


def _remap(
    profile: Mapping[str, Any] | None, lines: Mapping[int, int]
) -> Mapping[str, Any] | None:
    if not profile or "sites" not in profile or not lines:
        return profile
    sites: dict[str, Any] = {}
    if not isinstance(profile["sites"], Mapping):
        raise TypeError(
            "profile.sites must map line:column to region-specific profiles"
        )
    for location, settings in profile["sites"].items():
        line, _, column = location.partition(":")
        if not line.isdecimal() or not column.isdecimal():
            raise ValueError(f"Expected line:column for profile site {location!r}")
        if int(line) in lines:
            sites[f"{lines[int(line)]}:{column}"] = settings
    return {**profile, "sites": sites}


def _compile_unit(
    unit: Captured,
    path: Path,
    contents: bytes,
    classes: dict[str, nn.Module],
    samples: Mapping[nn.Module, tuple[torch.Tensor | None, ...]],
    options: Options,
    decisions: list[dict[str, Any]],
) -> SourceFile:
    from .rewrites import rewrite_source

    version: str = unit.revisions[path]
    original: str = contents.decode(source_encoding(contents))
    source: str = original
    helpers: dict[str, str] = {}
    relative: str = path.relative_to(project_root(unit.path)).as_posix()
    name: str
    model: nn.Module
    for name, model in classes.items():
        examples: tuple[torch.Tensor | None, ...] = samples.get(model, ())
        passes: tuple[str, ...] = (
            ("python",) if options.backend == "python" else ("python", options.backend)
        )
        if model is unit.model and (
            options.memory_budget_mb is not None or options.objective != "latency"
        ):
            passes = ("checkpoint", *passes)
        for backend in passes:
            lines: dict[int, int] = _lines(original, source)
            profile: Mapping[str, Any] | None = (
                _remap(options.profile, lines) if model is unit.model else None
            )
            plan: SourceEdits
            if backend == "checkpoint":
                from .checkpoint import checkpoint_source

                plan = checkpoint_source(
                    source,
                    name,
                    model,
                    examples,
                    target=options.target.gpu,
                    dtype=options.dtype,
                    memory_budget_mb=options.memory_budget_mb,
                    objective=options.objective,
                )
            elif backend == "python":
                plan = rewrite_source(
                    source,
                    name,
                    model,
                    examples,
                    target=options.target.gpu,
                    dtype=options.dtype,
                    mode=options.mode,
                    semantics=options.semantics,
                    rewrite_policy=options.rewrite_policy,
                    profile=profile,
                )
            else:
                from proofline.compiler.specialization import lower_regions

                plan = lower_regions(
                    source,
                    name,
                    model,
                    examples,
                    target=options.target.gpu,
                    backend=backend,
                    specialize=options.specialize,
                    dynamic=options.dynamic,
                    mode=options.mode,
                    semantics=options.semantics,
                    profile=profile,
                    dtype=options.dtype,
                )
            for key, code in plan.helpers.items():
                if helpers.setdefault(key, code) != code:
                    raise ValueError(
                        f"Different kernel implementations share the path {key!r}"
                    )
            anchors: dict[int, int] = {dst: src for src, dst in lines.items()}
            for index, row in enumerate(plan.decisions):
                line: int = row["line"]
                origin: int | None = anchors.get(line) if source != original else line
                anchor: str = f"{relative}:{version}:{name}:{backend}:{origin}:{row.get('column')}:{index}"
                decisions.append(
                    {
                        **row,
                        "site_id": _digest(anchor)[:24],
                        "source": relative,
                        "scope": name,
                        "line": origin if origin is not None else line,
                        "line_basis": "original" if origin is not None else "generated",
                    }
                )
            source = plan.source

    return SourceFile(original, source, helpers)


def prepare(captured: Captured, options: Options) -> Compilation:
    decisions: list[dict[str, Any]] = []
    sources: dict[Path, bytes] = {}
    for path in captured.owners:
        contents: bytes = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != captured.revisions[path]:
            raise ValueError(f"Source changed during capture: {path.name}")
        sources[path] = contents
    samples: dict[nn.Module, tuple[torch.Tensor | None, ...]] = region_samples(
        captured, sources
    )
    files: dict[Path, SourceFile] = {
        file: _compile_unit(
            captured, file, sources[file], classes, samples, options, decisions
        )
        for file, classes in captured.owners.items()
    }
    entry: SourceFile = files.pop(captured.path)
    if not decisions:
        decisions.append(
            {
                "kind": "reference",
                "status": "skipped",
                "line": 1,
                "reason": "No applicable source region for this backend, input domain and semantic policy.",
                "scope": type(captured.model).__qualname__,
                "source": captured.path.relative_to(
                    project_root(captured.path)
                ).as_posix(),
            }
        )
    metadata: dict[str, Any] = {
        field.name: getattr(options, field.name)
        for field in fields(options)
        if field.name != "target"
    }
    root: Path = project_root(captured.path)
    metadata["captured_revisions"] = {
        file.relative_to(root).as_posix(): digest
        for file, digest in captured.revisions.items()
    }
    if captured.framework_import:
        metadata["framework_import"] = captured.framework_import
    metadata["gpu"] = options.target.label
    if options.target.profile_sha256:
        metadata["profile_sha256"] = options.target.profile_sha256
    metadata.update(
        {
            "schema_version": 1,
            "resource_revision": options.target.gpu.resource_profile().revision(),
            "trace_dtype": str(parse_dtype(options.dtype)).removeprefix("torch."),
            "proofline_version": __version__,
            "torch_version": str(torch.__version__),
            "symbol": captured.symbol,
            "class_name": type(captured.model).__qualname__,
            "constructor": captured.constructor,
            "inputs": list(captured.inputs),
            "decisions": decisions,
            "state_mapping": "identity",
            "evidence": {"generated": True, "replayed": False, "measured": False},
        }
    )
    identity: str = json.dumps(
        metadata, sort_keys=True, ensure_ascii=False, allow_nan=False
    )
    content: str = "".join(
        _digest(file.original)
        + _digest(file.source)
        + "".join(_digest(code) for code in file.helpers.values())
        for file in (entry, *files.values())
    )
    metadata["plan_id"] = _digest(identity + content)
    return Compilation(entry, files, metadata)
