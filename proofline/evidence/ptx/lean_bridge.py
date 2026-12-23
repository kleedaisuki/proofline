from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from proofline.evidence._fp_bounds import _ensure_json_finite, _validate_positive_int
from proofline.graph.lean_utils import find_lean_bin

# ---------------------------------------------------------------------------
# Hygiene-Gated Local TensorLean Repository Bridge (MATH-17, MATH-23, #51 #6/#13)
# ---------------------------------------------------------------------------

_FORBIDDEN_LEAN_IMPORT_PREFIXES = ("Lean.Elab", "Lean.Meta", "IO", "System", "Init.System")
_BRIDGE_SKIP_DIRS = frozenset({".lake", ".git", "__pycache__", "node_modules", ".venv", "venv"})
_BRIDGE_MAX_FILES = 5000


def _strip_lean_comments_and_strings(src: str) -> str:
    """Nested-comment (`/- ... -/`), line-comment (`-- ...`), and string-literal aware Lean 4 stripper (MATH-17)."""
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    while i < n:
        ch = src[i]
        if block_depth > 0:
            if ch == "/" and i + 1 < n and src[i + 1] == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and i + 1 < n and src[i + 1] == "/":
                block_depth -= 1
                i += 2
                out.append(" ")
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "-":
            block_depth = 1
            i += 2
            continue
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if ch == '"':
            # Replace string literal contents with whitespace so `"sorry"` never triggers false hygiene failure!
            out.append(' ')
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == "\n":
                    out.append("\n")
                if src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_within_root(cand: Path, root: Path) -> bool:
    try:
        resolved = cand.resolve(strict=False)
        return resolved.is_relative_to(root)
    except (OSError, ValueError):
        return False


def run_tensorlean_bridge(
    repo_path: str | Path,
    *,
    build: bool = False,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Inspect a local Lean 4 / TensorLean repository with strict hygiene & path-boundary enforcement.

    Security note: setting `build=True` executes repository code (`verify.py` or `lake build`)
    with current user privileges and is ONLY permitted after all hygiene & symlink checks pass.
    Only pass `build=True` for trusted local repositories.
    """
    if not isinstance(build, bool):
        raise ValueError(f"build must be a bool, got {build!r}")
    t_out = _validate_positive_int(timeout_s, "timeout_s")

    raw_root = Path(repo_path)
    if not raw_root.exists() or not raw_root.is_dir():
        return _ensure_json_finite({
            "status": "absent",
            "ok": False,
            "repo_exists": False,
            "repo_path": str(raw_root),
            "lean_bin": find_lean_bin(),
            "lean_version": None,
            "toolchain": None,
            "build_executed": False,
            "hygiene": None,
            "build_result": None,
            "scope_note": "Repository path does not exist; no Lean inspection or build was run.",
        })

    root = raw_root.resolve()
    lean_bin = find_lean_bin()
    lean_version: str | None = None
    if lean_bin:
        try:
            vp = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=15, check=False)
            if vp.returncode == 0:
                lean_version = (vp.stdout or vp.stderr).strip().splitlines()[0] if (vp.stdout or vp.stderr).strip() else None
        except Exception:
            lean_version = None

    toolchain: str | None = None
    symlink_escapes: list[str] = []
    tc_file = root / "lean-toolchain"
    if tc_file.exists():
        if tc_file.is_symlink() or not _is_within_root(tc_file, root):
            symlink_escapes.append("lean-toolchain")
        else:
            try:
                toolchain = tc_file.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                toolchain = None

    # Pruned, symlink-safe traversal across the repository with `onerror` capturing PermissionError! (#64 #7/#8, #61 P1)
    sorry_files: list[str] = []
    admit_files: list[str] = []
    axiom_files: list[str] = []
    forbidden_imports: list[dict[str, str]] = []
    unreadable_files: list[str] = []
    unreadable_dirs: list[str] = []
    axiom_count = 0
    n_lean_files = 0
    scan_truncated = False

    def _on_walk_error(exc: OSError) -> None:
        fn_str = str(getattr(exc, "filename", "") or exc)
        try:
            rel_d = str(Path(fn_str).resolve(strict=False).relative_to(root)).replace("\\", "/")
        except Exception:
            rel_d = fn_str
        unreadable_dirs.append(rel_d)

    # Match attributed and/or modifier-prefixed `axiom` declarations (incl. `@[inline] axiom`, `noncomputable axiom`)
    _axiom_re = re.compile(
        r"(?m)^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|unsafe|local|scoped)\s+)*axiom\b"
    )
    # Match modifier-prefixed imports (incl. `public import`, `meta import`, `public meta import`)
    _import_re = re.compile(
        r"(?m)^\s*(?:(?:public|private|meta|scoped|all)\s+)*import\s+([A-Za-z0-9_.]+)"
    )

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        dp = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _BRIDGE_SKIP_DIRS:
                continue
            cand_d = dp / d
            if cand_d.is_symlink():
                rel = str(cand_d.relative_to(root)).replace("\\", "/")
                symlink_escapes.append(rel)
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            if not fn.endswith(".lean"):
                continue
            if n_lean_files >= _BRIDGE_MAX_FILES:
                scan_truncated = True
                break
            fpath = dp / fn
            rel = str(fpath.relative_to(root)).replace("\\", "/")
            if fpath.is_symlink() or not _is_within_root(fpath, root):
                symlink_escapes.append(rel)
                continue
            n_lean_files += 1
            try:
                raw_txt = fpath.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                unreadable_files.append(rel)
                continue

            code_txt = _strip_lean_comments_and_strings(raw_txt)
            if re.search(r"\bsorry\b", code_txt):
                sorry_files.append(rel)
            if re.search(r"\badmit\b", code_txt):
                admit_files.append(rel)
            ax_matches = _axiom_re.findall(code_txt)
            if ax_matches:
                axiom_count += len(ax_matches)
                axiom_files.append(rel)
            for m_imp in _import_re.finditer(code_txt):
                mod_name = m_imp.group(1)
                if any(mod_name == pref or mod_name.startswith(pref + ".") for pref in _FORBIDDEN_LEAN_IMPORT_PREFIXES):
                    forbidden_imports.append({"file": rel, "import": mod_name})
        if scan_truncated:
            break

    # Strict hygiene gate: also fails on unreadable_dirs! (#64 #7)
    hygiene_ok = bool(
        n_lean_files > 0
        and not sorry_files
        and not admit_files
        and axiom_count == 0
        and not forbidden_imports
        and not scan_truncated
        and not unreadable_files
        and not unreadable_dirs
        and not symlink_escapes
    )
    hygiene = {
        "n_lean_files": n_lean_files,
        "hygiene_ok": hygiene_ok,
        "sorry_files": sorry_files,
        "admit_files": admit_files,
        "axiom_files": axiom_files,
        "axiom_count": axiom_count,
        "forbidden_imports": forbidden_imports,
        "unreadable_files": unreadable_files,
        "unreadable_dirs": unreadable_dirs,
        "symlink_escapes": symlink_escapes,
        "scan_truncated": scan_truncated,
    }

    # Gate build execution STRICTLY on hygiene_ok (fixes #51 #6!)
    if not hygiene_ok:
        return _ensure_json_finite({
            "status": "hygiene_failed",
            "ok": False,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": False,
            "hygiene": hygiene,
            "build_result": None,
            "scope_note": "Hygiene check failed (missing Lean files, sorry/admit/axiom, forbidden import, unreadable file, truncation, or symlink escape); build/script execution was blocked.",
        })

    if not build:
        return _ensure_json_finite({
            "status": "inspected",
            "ok": True,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": False,
            "hygiene": hygiene,
            "build_result": None,
            "scope_note": "Static hygiene inspection passed; no build or theorem verification was executed (build=False).",
        })

    # Trusted build=True path: resolve scripts strictly within `root` and invoke with ABSOLUTE path (fixes MATH-23 & #51 #6!)
    verify_script: Path | None = None
    for rel_cand in (Path("proofs") / "tools" / "verify.py", Path("verify.py")):
        cand = root / rel_cand
        if cand.exists():
            if cand.is_symlink() or not _is_within_root(cand, root):
                hygiene["symlink_escapes"].append(str(rel_cand).replace("\\", "/"))
                hygiene["hygiene_ok"] = False
                return _ensure_json_finite({
                    "status": "hygiene_failed",
                    "ok": False,
                    "repo_exists": True,
                    "repo_path": str(root),
                    "lean_bin": lean_bin,
                    "lean_version": lean_version,
                    "toolchain": toolchain,
                    "build_executed": False,
                    "hygiene": hygiene,
                    "build_result": None,
                    "scope_note": "Verification script is a symlink or escapes repository root; execution blocked.",
                })
            if cand.is_file():
                verify_script = cand.resolve()
                break

    cmd: list[str]
    run_kind: str
    if verify_script is not None:
        cmd = [sys.executable, "-E", "-s", "-X", "utf8", "-B", str(verify_script)]
        run_kind = "script"
    else:
        lake_bin = shutil.which("lake")
        if not lake_bin:
            return _ensure_json_finite({
                "status": "build_failed",
                "ok": False,
                "repo_exists": True,
                "repo_path": str(root),
                "lean_bin": lean_bin,
                "lean_version": lean_version,
                "toolchain": toolchain,
                "build_executed": False,
                "hygiene": hygiene,
                "build_result": {"returncode": None, "stdout": "", "stderr": "lake binary not found in PATH"},
                "scope_note": "No verify.py script found and `lake` binary is not in PATH.",
            })
        cmd = [lake_bin, "build"]
        run_kind = "lake"

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=t_out,
            check=False,
        )
        passed = proc.returncode == 0
        # Honest status labels: NEVER claim "verified" from a script exit 0 or bare `lake build`! (MATH-17)
        status = ("script_passed" if run_kind == "script" else "build_passed") if passed else "build_failed"
        return _ensure_json_finite({
            "status": status,
            "ok": passed,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": True,
            "hygiene": hygiene,
            "build_result": {
                "kind": run_kind,
                "command": cmd,
                "returncode": int(proc.returncode),
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            },
            "scope_note": (
                "Trusted repository script/build exited cleanly after hygiene checks. "
                "Note: `script_passed`/`build_passed` reflects command exit status, not a theorem-specific Lean axiom audit."
                if passed
                else "Repository build/verification command failed."
            ),
        })
    except subprocess.TimeoutExpired:
        return _ensure_json_finite({
            "status": "build_failed",
            "ok": False,
            "repo_exists": True,
            "repo_path": str(root),
            "lean_bin": lean_bin,
            "lean_version": lean_version,
            "toolchain": toolchain,
            "build_executed": True,
            "hygiene": hygiene,
            "build_result": {"kind": run_kind, "command": cmd, "returncode": None, "stdout": "", "stderr": f"Timed out after {t_out}s"},
            "scope_note": f"Build command timed out after {t_out}s.",
        })
