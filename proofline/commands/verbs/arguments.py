"""Proofline arguments command support."""

from __future__ import annotations

import argparse
import math
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


def _parse_cli_backend_arg(val: str | None) -> str | None:
    if val is None:
        return None
    bs: str = str(val).strip().lower()
    if bs in ("cuda", "cpu", "mps"):
        return bs
    if bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
        return f"cuda:{int(bs.split(':', 1)[1])}"
    raise argparse.ArgumentTypeError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {val!r}")


def _parse_cli_seed_arg(val: str) -> int:
    try:
        iv: int = int(val, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"seed must be an integer, got {val!r}") from exc
    if iv < 0 or iv > (2**63 - 1):
        raise argparse.ArgumentTypeError(f"seed must be in [0, 2**63 - 1], got {iv}")
    return iv


def _parse_cli_nonempty_str(val: str) -> str:
    s: str = str(val).strip()
    if not s:
        raise argparse.ArgumentTypeError("value must be a non-empty string")
    return s


def _parse_cli_nonempty_raw_str(val: str) -> str:
    s: str = str(val)
    s_strip: str = s.strip()
    if not s_strip:
        raise argparse.ArgumentTypeError("value must be a non-empty string")
    if "\n" not in s and "\r" not in s and os.path.isfile(s_strip):
        return s_strip
    return s


def _parse_cli_float_bounds(
    val: str, *, min_val: float, max_val: float | None = None, exclusive_min: bool = False
) -> float:
    try:
        fv: float = float(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected finite float, got {val!r}") from exc
    if not math.isfinite(fv):
        raise argparse.ArgumentTypeError(f"value must be finite, got {val!r}")
    if (fv <= min_val) if exclusive_min else (fv < min_val):
        op: str = ">" if exclusive_min else ">="
        raise argparse.ArgumentTypeError(f"value must be {op} {min_val}, got {fv!r}")
    if max_val is not None and fv > max_val:
        raise argparse.ArgumentTypeError(f"value must be <= {max_val}, got {fv!r}")
    return fv


def _parse_cli_int_bounds(val: str, *, min_val: int, max_val: int | None = None) -> int:
    try:
        iv: int = int(val, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {val!r}") from exc
    if iv < min_val or (max_val is not None and iv > max_val):
        raise argparse.ArgumentTypeError(f"integer out of range: {iv}")
    return iv


def _parse_cli_pos_float(v: str) -> float:
    return _parse_cli_float_bounds(v, min_val=0.0, exclusive_min=True)


def _parse_cli_nonneg_float(v: str) -> float:
    return _parse_cli_float_bounds(v, min_val=0.0, exclusive_min=False)


def _parse_cli_unit_float(v: str) -> float:
    return _parse_cli_float_bounds(v, min_val=1e-3, max_val=1.0, exclusive_min=False)


def _parse_cli_ge1_float(v: str) -> float:
    return _parse_cli_float_bounds(v, min_val=1.0, exclusive_min=False)


def _parse_cli_pos_int(v: str) -> int:
    return _parse_cli_int_bounds(v, min_val=1)


def _parse_cli_nonneg_int(v: str) -> int:
    return _parse_cli_int_bounds(v, min_val=0)


def _parse_cli_regs_int(v: str) -> int:
    return _parse_cli_int_bounds(v, min_val=1, max_val=255)


def _parse_cli_patience_int(v: str) -> int:
    return _parse_cli_int_bounds(v, min_val=1, max_val=100)


def _parse_cli_topk_int(v: str) -> int:
    return _parse_cli_int_bounds(v, min_val=1, max_val=200)


def _parse_kv_dims(raw: str, flag_name: str = "dims") -> dict[str, int]:
    out: dict[str, int] = {}
    for tok in raw.split(","):
        tok_s: str = tok.strip()
        if not tok_s:
            continue
        if "=" not in tok_s:
            raise ValueError(f"--{flag_name} entries must be 'k=int', got {tok_s!r}")
        k_s, v_s = tok_s.split("=", 1)
        out[k_s.strip()] = int(v_s.strip())
    return out


def _materialize_fx_cli_inputs(raw_in: str, *, flag: str = "--input") -> Tensor | tuple[Tensor, ...]:
    import torch

    from proofline.commands.models import parse_input_spec

    segs: list[str] = [seg.strip() for seg in raw_in.strip().split(";") if seg.strip()]
    if not segs:
        raise ValueError(f"{flag} must contain at least one shape spec, got {raw_in!r}")

    def _one(seg_s: str) -> Tensor:
        sp: Any = parse_input_spec(seg_s)
        return torch.randn(tuple(sp.shape), dtype=torch.float32) if torch.is_tensor(sp) else torch.randn(*sp)

    return tuple(_one(seg) for seg in segs) if len(segs) > 1 else _one(segs[0])
