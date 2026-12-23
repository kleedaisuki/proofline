"""Publish editable, importable source and a patch against the same revision."""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from contextlib import ExitStack
from importlib.util import cache_from_source
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from proofline.host.source import Bundle, SourceTree, source_encoding, source_root

from ._patch import make_patch, project_root


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _relative(name: str) -> Path:
    path: Path = Path(name)
    if path.anchor or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a relative artifact name, got {name!r}")
    return path


def _write(files: dict[Path, bytes]) -> None:
    # Stage on each destination filesystem. Install the manifest last, and
    # roll back previously replaced files if a later destination fails.
    with ExitStack() as cleanup:
        staged: dict[Path, Path] = {}
        roots: dict[Path, Path] = {}
        for dest, data in files.items():
            parent: Path = dest.parent
            if parent not in roots:
                parent.mkdir(exist_ok=True, parents=True)
                roots[parent] = Path(
                    cleanup.enter_context(TemporaryDirectory(dir=parent))
                )
            staged[dest] = roots[parent] / dest.name
            staged[dest].write_bytes(data)
        with ExitStack() as rollback:
            for dest, temp in staged.items():
                if dest.exists():
                    backup: Path = (
                        Path(cleanup.enter_context(TemporaryDirectory(dir=dest.parent)))
                        / dest.name
                    )
                    backup.write_bytes(dest.read_bytes())
                    backup.chmod(dest.stat().st_mode)
                    rollback.callback(backup.replace, dest)
                else:
                    rollback.callback(dest.unlink, missing_ok=True)
                temp.replace(dest)
                if dest.suffix == ".py":
                    # Python's timestamp cache compares only whole seconds and
                    # size. Repeated exports can change code and match both.
                    for level in ("", "1", "2"):
                        bytecode: Path = Path(
                            cache_from_source(str(dest), optimization=level)
                        )
                        bytecode.unlink(missing_ok=True)
            rollback.pop_all()


def publish(
    path: Path,
    symbol: str,
    source: str,
    helpers: dict[str, str],
    *,
    output: Path | None,
    patch: Path | None,
    manifest: dict[str, Any],
    support: dict[str, str],
    extra: Mapping[Path, tuple[str, dict[str, str]]] | None = None,
    expected: Mapping[Path, str] | None = None,
) -> dict[str, Any]:
    """Publish a source snapshot and its evidence. Relative paths in a patch
    start at the project root; relative paths within a package start at output.
    """
    if output is None and patch is None:
        raise ValueError("Provide output or patch to publish an export")
    path = path.resolve()
    root: Path = project_root(path)
    for revision, expected_digest in manifest.get("captured_revisions", {}).items():
        if _digest((root / revision).read_bytes()) != expected_digest:
            raise ValueError(f"Source changed during compilation; recompile {revision}")
    base: Path = source_root(path)
    entry: Path = path.relative_to(base)
    relative: Path = path.relative_to(root)
    changes: dict[Path, tuple[bytes | None, bytes]] = {}
    overrides: dict[Path, bytes] = {}
    additions: dict[Path, set[Path]] = {}
    originals: dict[str, str] = {}
    rewritten: dict[str, str] = {}
    for location, (text, generated) in {
        path: (source, helpers),
        **(extra or {}),
    }.items():
        file: Path = location.resolve()
        original: bytes = file.read_bytes()
        encoding: str = source_encoding(original)
        if expected is not None and expected[file] != original.decode(encoding):
            raise ValueError(
                f"Source changed during compilation; recompile {file.relative_to(root)}"
            )
        edited: bytes = text.encode(encoding)
        name: Path = file.relative_to(root)
        rel: Path = file.relative_to(base)
        originals[name.as_posix()] = _digest(original)
        rewritten[name.as_posix()] = _digest(edited)
        changes[name] = (original, edited)
        overrides[rel] = edited
        additions[rel] = set()
        for key, helper_source in generated.items():
            helper: Path = file.parent / _relative(key)
            helper_rel: Path = helper.relative_to(base)
            data: bytes = helper_source.encode("utf-8")
            if helper.exists():
                if helper == file or helper.read_bytes() != data:
                    raise ValueError(
                        f"Generated helper conflicts with project file: {key}"
                    )
            elif helper_rel in overrides and overrides[helper_rel] != data:
                raise ValueError(f"Conflicting generated helpers: {key}")
            else:
                changes[helper.relative_to(root)] = (None, data)
            overrides[helper_rel] = data
            additions[rel].add(helper_rel)

    symbols: tuple[str, ...] = (symbol,)
    cls: str = manifest.get("class_name", "")
    if cls and any(
        isinstance(node, ast.ClassDef) and node.name == cls.split(".")[0]
        for node in ast.parse(source).body
    ):
        symbols += (cls,)
    bundle: Bundle
    if manifest.get("framework_import"):
        # A torch.nn:Linear selector denotes an installed dependency. Re-export
        # the public symbol; vendoring PyTorch would change its type identity.
        root_name: str = symbol.split(".")[0]
        proxy: dict[Path, bytes] = {
            Path("__init__.py"): f"from .model import {root_name}\n".encode(),
            Path(
                "model.py"
            ): f"from {manifest['framework_import']} import {root_name}\n".encode(),
        }
        bundle = Bundle(proxy, Path("model.py"), frozenset({path}), ("torch",), ())
    else:
        bundle = SourceTree(base, overrides, additions).build(entry, symbols)
    if output is not None:
        folder: Path = output.resolve()
    else:
        assert patch is not None
        folder = patch.parent.resolve()
    artifacts: dict[Path, bytes] = dict(bundle.files) if output is not None else {}
    for key, text in support.items():
        name = _relative(key)
        if name in artifacts:
            raise ValueError(f"Replay script conflicts with packaged module: {key}")
        artifacts[name] = text.encode("utf-8")
    for name, data in artifacts.items():
        if name.suffix == ".py":
            compile(data, str(name), "exec", dont_inherit=True)
    metadata: Path = folder / "optimization.json"
    files: dict[Path, bytes] = {folder / name: data for name, data in artifacts.items()}
    result: dict[str, Any] = {
        **manifest,
        "package": output is not None,
        "source": relative.as_posix(),
        "source_sha256": originals[relative.as_posix()],
        "rewritten_sha256": rewritten[relative.as_posix()],
        "source_revisions": originals,
        "rewritten_revisions": rewritten,
        "entry": bundle.entry.as_posix() if output is not None else None,
        "dependencies": list(bundle.dependencies),
        "relocated_imports": list(bundle.adapted) if output is not None else [],
        "files": {
            name.as_posix(): _digest(data) for name, data in sorted(artifacts.items())
        },
    }
    if patch is not None:
        patch = patch.parent.resolve() / patch.name
        if patch in files or patch == metadata:
            raise ValueError("Patch path overlaps package or evidence")
        diff: bytes = make_patch(changes)
        result["patch_changed"] = bool(diff)
        result["patch_sha256"] = _digest(diff)
        files[patch] = diff
    files[metadata] = (
        json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode()
    for dest in files:
        if dest.is_symlink() or dest.resolve() in bundle.origins:
            raise ValueError(f"Export would overwrite source or symlink: {dest}")
        if dest != patch and not dest.resolve().is_relative_to(folder):
            raise ValueError(f"Export destination is outside the package: {dest}")
    # Generated sources are intended to be edited by their owners. On a
    # repeat export replace only unchanged generated files, not user edits.
    previous: dict[str, Any] = {}
    if metadata.is_file() and metadata.stat().st_size:
        previous = json.loads(metadata.read_bytes())
        if not isinstance(previous, dict) or not isinstance(
            previous.get("files"), dict
        ):
            raise ValueError(f"Output contains unrelated metadata: {metadata}")
    for name in artifacts:
        dest = folder / name
        if not dest.is_file():
            continue
        content: bytes = dest.read_bytes()
        if (
            content
            and content != files[dest]
            and _digest(content) != previous.get("files", {}).get(name.as_posix())
        ):
            raise ValueError(
                f"File has local changes; export to a fresh destination: {dest}"
            )
    if patch is not None and patch.is_file():
        patch_content: bytes = patch.read_bytes()
        if (
            patch_content
            and patch_content != files[patch]
            and _digest(patch_content) != previous.get("patch_sha256")
        ):
            raise ValueError(
                f"File has local changes; export to a fresh destination: {patch}"
            )
    _write(files)
    # Tuples and integer map keys acquire their JSON representation here;
    # Python, CLI and saved evidence must agree on the reported plan.
    published: dict[str, Any] = json.loads(files[metadata])
    return published
