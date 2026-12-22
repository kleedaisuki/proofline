"""JSON Schema primitives shared by the wire-level tool declarations."""

from __future__ import annotations

from typing import Any


def _s(
    desc: str | None = None,
    *,
    default: str | None = None,
    enum: list[str] | None = None,
    nonempty: bool = False,
    pattern: str | None = None,
    min_len: int | None = None,
    max_len: int | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "string"}
    if nonempty:
        d["minLength"], d["pattern"] = 1, "\\S"
    if min_len is not None:
        d["minLength"] = min_len
    if max_len is not None:
        d["maxLength"] = max_len
    if pattern is not None:
        d["pattern"] = pattern
    if enum is not None:
        d["enum"] = enum
    if default is not None:
        d["default"] = default
    if desc is not None:
        d["description"] = desc
    return d


def _ns(desc: str | None = None, *, default: str | None = None) -> dict[str, Any]:
    return _s(desc, default=default, nonempty=True)


def _b(desc: str | None = None, *, default: bool | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "boolean"}
    if default is not None:
        d["default"] = default
    if desc is not None:
        d["description"] = desc
    return d


def _i(
    lo: int | None = None, hi: int | None = None, *, default: int | None = None, desc: str | None = None
) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "integer"}
    if default is not None:
        d["default"] = default
    if lo is not None:
        d["minimum"] = lo
    if hi is not None:
        d["maximum"] = hi
    if desc is not None:
        d["description"] = desc
    return d


def _n(
    lo: float | None = None,
    hi: float | None = None,
    *,
    gt: float | None = None,
    default: float | None = None,
    desc: str | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "number"}
    if default is not None:
        d["default"] = default
    if lo is not None:
        d["minimum"] = lo
    if gt is not None:
        d["exclusiveMinimum"] = gt
    if hi is not None:
        d["maximum"] = hi
    if desc is not None:
        d["description"] = desc
    return d


def _act_branch(
    act: str,
    props: dict[str, Any],
    keys: list[str] | tuple[str, ...] | None = None,
    *,
    req: list[str] | tuple[str, ...] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p: dict[str, Any] = {"action": {"const": act}}
    if keys is not None:
        for k in keys:
            # Defaults can differ by action: monoid proofs and einsum
            # cross-checks both use verify_z3 with independent policies.
            p[k] = {field: value for field, value in props[k].items() if field != "description"}
    else:
        p.update(props)
    then: dict[str, Any] = {}
    if req is not None:
        then["required"] = ["action", *req]
    if extra:
        then.update(extra)
    then["properties"] = p
    then["additionalProperties"] = False
    return {"if": {"properties": {"action": {"const": act}}}, "then": then}


_INT64_MAX = 9223372036854775807
_OBJ: dict[str, Any] = {"type": "object"}
_BACKEND_RE = "^(cuda|cpu|mps|cuda:[0-9]+)$"
_STR_OR_NONEMPTY_OBJ: dict[str, Any] = {"anyOf": [_ns(), {"type": "object", "minProperties": 1}]}
_STR_OBJ_ARR: dict[str, Any] = {"anyOf": [_ns(), _OBJ, {"type": "array"}]}
_RECOMPUTE_ENUM = ["auto", "store_all", "recompute_cheap"]
_RED_OP_ENUM = ["rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"]
_LAUNCH_MODE_ENUM = [
    "eager_triton_python",
    "eager_cpp_aot_launcher",
    "cuda_graph_capture",
    "pdl_cuda_graph_chain",
    "grouped_single_launch",
    "persistent_megakernel",
]
_FORGE_FAM_ENUM = ["gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"]
_BWD_GATE: dict[str, Any] = {
    "if": {"properties": {"include_backward": {"const": True}}, "required": ["include_backward"]},
    "else": {"not": {"anyOf": [{"required": ["recompute_policy"]}, {"required": ["memory_budget_mb"]}]}},
}
