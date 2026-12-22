"""Proofline calibrate command support."""

from __future__ import annotations

import argparse
import json
from typing import Any

from proofline.commands.options import CommandParser


def _cmd_calibrate(argv: list[str]) -> None:
    from proofline.hardware.calibrate import main as cal_main
    from proofline.presentation.ecosystem import format_profile_submission

    if any(x == "--submit" or x.startswith("--submit=") for x in argv):
        p: CommandParser = CommandParser(
            section="calibrate",
            prog="proofline calibrate",
            description="Format hardware profile for community submission.",
        )
        p.add_argument("--submit", required=True, metavar="PROFILE_JSON")
        p.add_argument("--json", action="store_true")
        a: argparse.Namespace = p.parse_args(argv)
        sub: dict[str, Any] = format_profile_submission(a.submit)
        if a.json:
            print(json.dumps(sub, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(sub["github_markdown"])
            print(f"Submit URL: {sub['submit_url']}")
        return
    cal_main(argv)
