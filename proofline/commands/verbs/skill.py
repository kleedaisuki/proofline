"""Read the installed agent skill one page at a time, independently of model policy."""

from __future__ import annotations

import argparse
import json
import sys
from difflib import get_close_matches
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from proofline import __version__

if TYPE_CHECKING:
    if sys.version_info >= (3, 11):
        from importlib.resources.abc import Traversable
    else:
        from importlib.abc import Traversable


def _references(root: Traversable) -> dict[str, Traversable]:
    # Resolve input against the packaged names, never the caller's checkout.
    return {
        entry.name.removesuffix(".md"): entry
        for entry in (root / "references").iterdir()
        if entry.name.endswith(".md") and entry.is_file()
    }


def _title(page: Traversable) -> str:
    with page.open("r", encoding="utf-8") as stream:
        return stream.readline().removeprefix("# ").strip()


def _cmd_skill(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline skill",
        description="Read the bundled agent skill. Start with the short SKILL.md, then read one task.",
        epilog="Examples: proofline skill check; proofline skill compile; proofline skill --list --json",
        allow_abbrev=False,
    )
    selection: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "topic", nargs="?", help="Command, topic, or relative link from SKILL.md"
    )
    selection.add_argument("--list", action="store_true", help="List topics and titles")
    output: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Emit versioned JSON")
    output.add_argument(
        "--path", action="store_true", help="Print the installed page path"
    )
    args: argparse.Namespace = parser.parse_args(argv)
    root: Traversable = files("proofline") / "skills" / "proofline"
    topic: str = (
        (args.topic or "skill")
        .casefold()
        .removeprefix("references/")
        .removesuffix(".md")
    )
    identity: dict[str, str] = {"name": "proofline", "version": __version__}
    if args.list or topic == "list":
        if args.path:
            parser.error(
                "--path selects a single page; use 'proofline skill --path' for SKILL.md"
            )
        rows: list[dict[str, str]] = [
            {"topic": key, "title": _title(page), "path": f"references/{page.name}"}
            for key, page in sorted(_references(root).items())
        ]
        if args.json:
            print(json.dumps({**identity, "topics": rows}, ensure_ascii=False))
        else:
            for row in rows:
                print(f"{row['topic']:<16} {row['title']}")
        return

    page: Traversable
    relative: str
    if topic == "skill":
        page = root / "SKILL.md"
        relative = page.name
    else:
        pages: dict[str, Traversable] = _references(root)
        if topic not in pages:
            match: list[str] = get_close_matches(topic, pages, n=1)
            hint: str = f" Try 'proofline skill {match[0]}'." if match else ""
            parser.error(
                f"unknown topic {args.topic!r}.{hint} See 'proofline skill --list'."
            )
        page = pages[topic]
        relative = f"references/{page.name}"
    if args.path:
        if not isinstance(page, Path):
            parser.error(
                "this installation uses an archive; omit --path to read the page"
            )
        print(page.resolve())
        return
    markdown: str = page.read_text(encoding="utf-8")
    if args.json:
        print(
            json.dumps(
                {**identity, "topic": topic, "path": relative, "markdown": markdown},
                ensure_ascii=False,
            )
        )
    else:
        sys.stdout.write(markdown)
