"""Parse configured launch parameters identically in CLI, lint and verification."""

from __future__ import annotations

from proofline.config import settings


def parse_grid(raw: str) -> tuple[int, ...]:
    raw_grid_parts: list[str] = raw.split(",")
    if not raw.strip() or any(not part.strip() for part in raw_grid_parts):
        raise ValueError(
            f"--grid must be a comma-separated list of positive integers without empty entries, got {raw!r}"
        )
    grid_vals: list[int] = []
    for part in raw_grid_parts:
        try:
            gv: int = int(part.strip())
        except ValueError as exc:
            raise ValueError(
                f"--grid dimension must be an integer, got {part!r}"
            ) from exc
        if gv <= 0:
            raise ValueError(f"--grid dimensions must be > 0, got {gv}")
        grid_vals.append(gv)
    return tuple(grid_vals)


def parse_blocks(raw: str) -> dict[str, int]:
    blocks: dict[str, int] = {}
    if raw.strip():
        for part in raw.split(","):
            p_str: str = part.strip()
            if not p_str or "=" not in p_str:
                raise ValueError(
                    f"--block entries must have KEY=INT format without empty items, got {part!r}"
                )
            k, v = p_str.split("=", 1)
            k_s, v_s = k.strip(), v.strip()
            if not k_s or not v_s:
                raise ValueError(f"--block entry has empty key or value: {part!r}")
            if k_s in blocks:
                raise ValueError(f"Duplicate --block key: {k_s!r}")
            try:
                bv: int = int(v_s)
            except ValueError as exc:
                raise ValueError(
                    f"--block value for {k_s!r} must be an integer, got {v_s!r}"
                ) from exc
            if bv <= 0:
                raise ValueError(f"--block value for {k_s!r} must be > 0, got {bv}")
            blocks[k_s] = bv
    return blocks


def launch_parameters(
    grid: int | tuple[int, ...] | None,
    block_sizes: dict[str, int] | None,
) -> tuple[int | tuple[int, ...], dict[str, int]]:
    if grid is None:
        grid = parse_grid(settings("lint_triton")["grid"])
    if block_sizes is None:
        block_sizes = parse_blocks(settings("lint_triton")["block"])
    return grid, block_sizes
