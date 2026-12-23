"""The historical command model imports and the flat CLI's parallelism grammar."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Any

from proofline.host.models import (
    _CLI_DTYPE_MAP,
    TensorSpec,
    _instantiate_model,
    _load_target_parts,
    _split_spec_and_call,
    load_source_file,
    load_target,
    parse_input_spec,
    parse_tensor_specs,
)

if TYPE_CHECKING:
    from proofline.fleet.distributed import ParallelStrategy

__all__ = [
    "_CLI_DTYPE_MAP",
    "TensorSpec",
    "_instantiate_model",
    "_load_target_parts",
    "_split_spec_and_call",
    "load_source_file",
    "load_target",
    "parse_input_spec",
    "parse_tensor_specs",
]


def _parse_parallel_strategy(spec: str) -> ParallelStrategy:
    from proofline.fleet.distributed import ParallelStrategy

    aliases = {
        "zero": "zero_stage",
        "sp": "sequence_parallel",
        "protocol": "comm_protocol",
        "microbatches": "num_microbatches",
    }
    integers = {"dp", "tp", "pp", "cp", "ep", "zero_stage", "num_microbatches"}
    booleans = {"sequence_parallel", "async_tp_overlap"}
    truth = {"0": False, "1": True, "false": False, "true": True}
    values: dict[str, Any] = {}
    for entry in spec.split(","):
        key, sep, value = entry.partition("=")
        key, value = key.strip(), value.strip()
        key = aliases.get(key, key)
        if not sep or not value or key in values:
            raise argparse.ArgumentTypeError(
                f"expected a unique key=value assignment, got {entry!r}"
            )
        try:
            if key in integers:
                values[key] = int(value)
            elif key in booleans:
                values[key] = truth[value.lower()]
            elif key == "moe_skew_factor":
                values[key] = float(value)
            elif key == "comm_protocol":
                values[key] = value
            else:
                raise argparse.ArgumentTypeError(f"unknown distributed option {key!r}")
        except (KeyError, ValueError) as exc:
            raise argparse.ArgumentTypeError(
                f"invalid value for {key}: {value!r}"
            ) from exc
    try:
        return ParallelStrategy(**values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
