"""Ship the same standalone replay code that the development tests exercise."""

from __future__ import annotations

from pathlib import Path


def scripts() -> dict[str, str]:
    return {
        "validation.py": Path(__file__)
        .with_name("_replay.py")
        .read_text(encoding="utf-8"),
        "benchmark.py": '''"""Validate, then time matched calls on the selected device."""

import runpy
from pathlib import Path


if __name__ == "__main__":
    replay = runpy.run_path(str(Path(__file__).with_name("validation.py")))
    replay["main"](benchmark=True)
''',
    }
