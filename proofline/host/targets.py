"""Named, inheritable factory recipes. Loading a catalog never imports user code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._compat import preserve_record_paths
from proofline.config import Catalog, to_plain


@dataclass(frozen=True)
class Target:
    spec: str
    inputs: str | None


def _decode(name: str, row: Mapping[str, Any]) -> Target:
    from proofline.host.models import _split_spec_and_call, parse_signature

    extras: set[str] = set(row) - {"target", "args", "params", "input"}
    if extras:
        raise ValueError(f"unknown recipe fields {sorted(extras)}")
    spec: Any = row.get("target")
    inputs: Any = row.get("input")
    if not isinstance(spec, str) or not spec.strip() or spec.startswith("@"):
        raise ValueError("expected a direct target (use extends for inheritance)")
    if inputs is not None and (not isinstance(inputs, str) or not inputs.strip()):
        raise ValueError("input must be a non-empty shape specification")
    if inputs is not None:
        parse_signature(inputs)
    args: Any = row.get("args", ())
    params: Any = row.get("params", {})
    if not isinstance(params, Mapping) or not all(k.isidentifier() for k in params):
        raise ValueError("expected a table of named constructor parameters")
    if not isinstance(args, (tuple, list)):
        raise TypeError("expected an array of positional constructor arguments")
    if args or params:
        _, _, positional, named, _ = _split_spec_and_call(spec)
        if positional or named or spec.endswith(")"):
            raise ValueError(
                "place constructor arguments either in target or in args/params"
            )
        # Render only ordinary data literals. The normal factory parser remains the
        # authority for positional arguments, keywords and nested value semantics.
        parts: list[str] = [repr(v) for v in to_plain(args)]
        parts.extend(f"{k}={v!r}" for k, v in to_plain(params).items())
        spec = f"{spec}({','.join(parts)})"
        _split_spec_and_call(spec)
    elif ":" in spec and "(" in spec:
        _split_spec_and_call(spec)
    return Target(spec, inputs)


TARGETS: Catalog[Target] = Catalog("targets", _decode)


def resolve_target(spec: str, inputs: str | None) -> Target:
    if not spec.startswith("@"):
        return Target(spec, inputs)
    try:
        recipe: Target = TARGETS[spec[1:]]
    except KeyError as exc:
        raise ValueError(
            f"unknown target recipe {spec!r}; use 'config show --catalog targets'"
        ) from exc
    return Target(recipe.spec, recipe.inputs if inputs is None else inputs)


preserve_record_paths("proofline.commands.targets", Target)
