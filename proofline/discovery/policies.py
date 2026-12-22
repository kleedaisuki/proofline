"""Decode the discovery front end once per configuration snapshot."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, settings
from proofline.engine import Expression, compile_expression

SEMIRING_KINDS: tuple[str, ...] = (
    "linear_recurrence",
    "ssm",
    "mamba2",
    "linear_attention",
    "gla",
    "nonlinear_recurrence",
    "online_monoid",
)

ONLINE_MONOID_OPS: tuple[str, ...] = (
    "softmax",
    "attention",
    "layernorm",
    "welford_variance",
    "logsumexp",
)


class FXPass(str, Enum):
    """Names shared between validation and the lazy FX implementation."""

    NORM_AFFINE = "norm_affine"
    MLA = "mla"
    MLA_OUTPUT = "mla_output"
    SCALE = "scale"
    MERGE = "merge"
    LINEAR_CHAIN = "linear_chain"


_RULES: frozenset[str] = frozenset(
    {
        "transpose_matmul",
        "matmul_reassociate",
        "strassen",
        "distribute",
        "absorb_affine",
        "absorb_scale",
        "kronecker_vec",
        "woodbury",
        "winograd_f2",
        "winograd_f4",
        "fft",
        "welford",
        "single_pass_variance",
    }
)

_INTEGRAL: dict[str, set[str]] = {
    "hbl": {
        "exact_operand_limit",
        "fill_rounds",
        "balance_rounds",
        "simplex_iteration_limit",
        "tile_min",
        "tile_max",
        "tile_k_max",
        "tile_k_default",
    },
    "egraph": {
        "max_nodes",
        "max_expression_nodes",
        "max_iterations",
        "strassen_min_size",
        "strassen_leaf_size",
        "fft_min_kernel",
    },
    "recurrence": {"chunk_launches", "state_tile_cap"},
    "fx": set(),
}
_REAL: dict[str, set[str]] = {
    "hbl": {"tile_tolerance"},
    "egraph": {"slower_ratio", "min_launch_us"},
    "recurrence": {
        "chunk_overhead_us",
        "scan_min_sync_us",
        "scan_sync_factor",
        "associativity_tolerance",
    },
    "fx": {"rtol", "atol", "absorption_ratio", "promotion_ratio"},
}
_LISTS: dict[str, set[str]] = {
    "hbl": set(),
    "egraph": {"enabled_rules"},
    "recurrence": {"chunks"},
    "fx": {"nonlinear_names", "passes"},
}


def _policy(name: str, row: Mapping[str, Any]) -> Mapping[str, Any]:
    if name not in _INTEGRAL:
        raise ValueError(f"unknown discovery policy {name!r}")
    extra: set[str] = set(row) - _INTEGRAL[name] - _REAL[name] - _LISTS[name]
    if name == "fx":
        strict_bool(row["chain_canonical"], "chain_canonical")
        extra.discard("chain_canonical")
    if extra:
        raise ValueError(f"unknown policy fields: {sorted(extra)}")
    key: str
    for key in _INTEGRAL[name]:
        allow_zero: bool = key in (
            "fill_rounds",
            "balance_rounds",
            "exact_operand_limit",
            "max_iterations",
        )
        value: int = strict_int(row[key], key, min_val=0 if allow_zero else 1)
        if key.startswith("tile_") and value & (value - 1):
            raise ValueError(f"{key} must be a power of two")
    for key in _REAL[name]:
        strict_float(
            row[key],
            key,
            min_val=0.0,
            exclusive_min=key
            not in {
                "rtol",
                "atol",
                "scan_min_sync_us",
                "scan_sync_factor",
                "chunk_overhead_us",
                "tile_tolerance",
            },
        )
    for key in _LISTS[name]:
        values: tuple[Any, ...] = row[key]
        if not isinstance(values, tuple):
            raise ValueError(f"{key} must be an array")
        if key == "chunks":
            if not values:
                raise ValueError("chunks must contain at least one size")
            for size in values:
                strict_int(size, "chunk size", min_val=1)
        elif not all(isinstance(item, str) and item for item in values):
            raise ValueError(f"{key} must contain names")
        elif key == "passes":
            for phase in values:
                FXPass(phase)
        elif key == "enabled_rules" and set(values) - _RULES:
            raise ValueError(f"unknown rule(s): {sorted(set(values) - _RULES)}")
    if name == "hbl" and row["tile_min"] > min(row["tile_max"], row["tile_k_max"]):
        raise ValueError("tile_min exceeds a tile upper bound")
    return row


@dataclass(frozen=True, slots=True)
class StabilityModel:
    formula: Expression
    storage_sensitive: bool
    overflow_formats: frozenset[str]
    overflow_when: Expression
    mechanism: str
    notes: str


def _stability(name: str, row: Mapping[str, Any]) -> StabilityModel:
    extra: set[str] = set(row) - {
        "formula",
        "storage_sensitive",
        "overflow_formats",
        "overflow_when",
        "mechanism",
        "notes",
    }
    if extra:
        raise ValueError(f"unknown stability fields: {sorted(extra)}")
    variables: tuple[str, ...] = ("n", "kappa", "ratio", "max_finite", "leaf_size")
    formats: tuple[str, ...] = row.get("overflow_formats", ())
    if not isinstance(formats, tuple) or not all(isinstance(f, str) for f in formats):
        raise ValueError("overflow_formats must be an array of names")
    if not isinstance(row.get("mechanism", name), str) or not isinstance(
        row.get("notes", ""), str
    ):
        raise ValueError("mechanism and notes must be strings")
    return StabilityModel(
        compile_expression(row["formula"], variables),
        strict_bool(row.get("storage_sensitive", False), "storage_sensitive"),
        frozenset(formats),
        compile_expression(row.get("overflow_when", 1), variables),
        row.get("mechanism", name),
        row.get("notes", ""),
    )


_INPUTS: tuple[str, ...] = (
    "batch_tokens",
    "seq_len",
    "hidden_dim",
    "latent_dim",
    "rank",
    "kernel_size",
    "mean_to_std_ratio",
)
_TENSOR_CALLS: dict[str, int] = {
    "Scale": 2,
    "LayerNorm": 3,
    "RMSNorm": 2,
    "Kronecker": 3,
    "Softmax": 1,
}
_INTRINSICS: dict[str, set[str]] = {
    "woodbury_dense_solve": {"d", "r", "kappa"},
    "conv2d_direct": {"b", "cin", "cout", "h", "w", "k"},
    "variance_two_pass": {"rows", "cols", "mean_to_std_ratio"},
}


def _let(
    row: Mapping[str, Any], names: list[str]
) -> tuple[tuple[str, Expression], ...]:
    bindings: list[tuple[str, Expression]] = []
    raw: Mapping[str, Any] = row.get("let", {})
    if not isinstance(raw, Mapping):
        raise ValueError("let must be a mapping")
    for key, formula in raw.items():
        if key in names or not key.isidentifier():
            raise ValueError(f"invalid or duplicate variable: {key}")
        bindings.append((key, compile_expression(formula, names)))
        names.append(key)
    return tuple(bindings)


_COST_INPUTS: dict[str, tuple[str, ...]] = {
    "matmul": ("batch", "m", "k", "n", "left", "right", "leaf_size"),
    "strassen_matmul": ("batch", "m", "k", "n", "left", "right", "leaf_size"),
    "add": (),
    "scale": (),
    "scale_rows": (),
    "softmax": (),
    "bias_add": ("fused",),
    "rmsnorm": ("affine",),
    "layernorm": ("affine",),
    "kronecker_dense": ("p", "q", "r", "s"),
    "kronecker_vec_fast": ("p", "q", "r", "s"),
    "woodbury_dense_solve": ("d", "r"),
    "woodbury_factored_solve": ("d", "r"),
    "conv2d_direct": ("b", "cin", "cout", "h", "w", "k"),
    "conv2d_winograd_f2x2": ("b", "cin", "cout", "h", "w", "k"),
    "conv2d_winograd_f4x4": ("b", "cin", "cout", "h", "w", "k"),
    "conv2d_fft": ("b", "cin", "cout", "h", "w", "k"),
    "variance_two_pass": ("rows", "cols"),
    "variance_welford": ("rows", "cols"),
    "variance_one_pass": ("rows", "cols"),
}


@dataclass(frozen=True, slots=True)
class NodeCost:
    algorithm: str
    inputs: tuple[str, ...]
    bindings: tuple[tuple[str, Expression], ...]
    work: Expression
    traffic: Expression
    kernels: Expression
    elementwise: bool

    def evaluate(self, values: Mapping[str, float]) -> tuple[float, float, int]:
        frame: list[float] = [values[name] for name in self.inputs]
        for _, expression in self.bindings:
            frame.append(expression.evaluate(frame))
        work: float = self.work.evaluate(frame)
        traffic: float = self.traffic.evaluate(frame)
        launches: float = self.kernels.evaluate(frame)
        kernels: int = int(launches)
        if not (work >= 0 and traffic >= 0 and launches >= 0 and kernels == launches):
            raise ValueError(
                f"{self.algorithm}: expected nonnegative costs and whole kernel count"
            )
        return work, traffic, kernels


def _cost(name: str, row: Mapping[str, Any]) -> NodeCost:
    extra: set[str] = set(row) - {
        "algorithm",
        "let",
        "work",
        "traffic",
        "kernels",
        "elementwise",
    }
    if extra:
        raise ValueError(f"unknown cost fields: {sorted(extra)}")
    elementwise: bool = strict_bool(row.get("elementwise", False), "elementwise")
    if name in _TENSOR_CALLS or name in {
        "var",
        "param",
        "scalar",
        "transpose",
        "concat",
    }:
        raise ValueError(f"{name!r} is reserved by the tensor IR")
    if elementwise == (name in _COST_INPUTS) or not name.isidentifier():
        raise ValueError(
            "new cost operators require an identifier and elementwise=true"
        )
    if row["algorithm"] not in AMPLIFICATION:
        raise ValueError(f"unknown amplification model: {row['algorithm']!r}")
    inputs: tuple[str, ...] = ("out", "width", "item", *_COST_INPUTS.get(name, ()))
    names: list[str] = list(inputs)
    bindings: tuple[tuple[str, Expression], ...] = _let(row, names)
    return NodeCost(
        row["algorithm"],
        inputs,
        bindings,
        compile_expression(row["work"], names),
        compile_expression(row["traffic"], names),
        compile_expression(row["kernels"], names),
        elementwise,
    )


def _extent(value: float, key: str) -> int:
    extent: int = int(value)
    if extent != value or extent < 1:
        raise ValueError(f"{key}: expected a positive integer dimension, got {value}")
    return extent


@dataclass(frozen=True, slots=True)
class TensorShape:
    name: str
    label: str
    const: bool
    axes: tuple[Expression, ...]


@dataclass(frozen=True, slots=True)
class Template:
    """A graph expression or a structured intrinsic with symbolic dimensions."""

    expr: str
    tensors: tuple[TensorShape, ...]
    allow_strassen: bool
    attributes: tuple[tuple[str, Expression], ...]
    bindings: tuple[tuple[str, Expression], ...]

    def instantiate(
        self, values: Mapping[str, float]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        args: list[float] = [values[key] for key in _INPUTS]
        name: str
        expr: Expression
        for name, expr in self.bindings:
            args.append(expr.evaluate(args))
        tensors: dict[str, Any] = {
            spec.name: {
                "shape": tuple(
                    _extent(axis.evaluate(args), spec.name) for axis in spec.axes
                ),
                "const": spec.const,
                "label": spec.label,
            }
            for spec in self.tensors
        }
        attributes: dict[str, Any] = {}
        for name, expr in self.attributes:
            result: float = expr.evaluate(args)
            if name in {"kappa", "mean_to_std_ratio"}:
                attributes[name] = strict_float(
                    result, name, min_val=1.0 if name == "kappa" else 0.0
                )
            else:
                attributes[name] = _extent(result, name)
        return tensors, attributes


def _template(name: str, row: Mapping[str, Any]) -> Template:
    names: list[str] = list(_INPUTS)
    bindings: tuple[tuple[str, Expression], ...] = _let(row, names)

    if "intrinsic" in row:
        op: str = row["intrinsic"]
        attrs: Mapping[str, Any] = row["attributes"]
        if set(row) - {"let", "intrinsic", "attributes"} or op not in _INTRINSICS:
            raise ValueError(f"expected a known intrinsic and attributes; got {op!r}")
        if not isinstance(attrs, Mapping) or set(attrs) != _INTRINSICS[op]:
            raise ValueError(f"{op} expects attributes {sorted(_INTRINSICS[op])}")
        return Template(
            op,
            (),
            False,
            tuple((k, compile_expression(v, names)) for k, v in attrs.items()),
            tuple(bindings),
        )

    if set(row) - {"let", "expr", "tensors", "allow_strassen"}:
        raise ValueError("expected expr, tensors, optional let and allow_strassen")
    expr: str = row["expr"]
    tensors: Mapping[str, Any] = row["tensors"]
    if (
        not isinstance(expr, str)
        or not expr.strip()
        or not isinstance(tensors, Mapping)
        or not tensors
    ):
        raise ValueError("expected a nonempty expr and a tensors table")
    try:
        parsed: ast.Expression = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid tensor expression: {exc}") from exc
    _validate_expr(parsed.body, tensors)
    specs: list[TensorShape] = []
    for symbol, spec in tensors.items():
        if (
            not symbol.isidentifier()
            or not isinstance(spec, Mapping)
            or set(spec) - {"shape", "const", "label"}
        ):
            raise ValueError(f"invalid tensor specification for {symbol!r}")
        shape: tuple[Any, ...] = spec["shape"]
        label: str = spec.get("label", symbol)
        if not isinstance(shape, tuple) or not shape or not isinstance(label, str):
            raise ValueError(f"{symbol} expects a nonempty shape and a string label")
        specs.append(
            TensorShape(
                symbol,
                label,
                strict_bool(spec.get("const", False), f"{symbol}.const"),
                tuple(compile_expression(extent, names) for extent in shape),
            )
        )
    return Template(
        expr,
        tuple(specs),
        strict_bool(row.get("allow_strassen", False), "allow_strassen"),
        (),
        tuple(bindings),
    )


def _validate_expr(node: ast.expr, tensors: Mapping[str, Any]) -> None:
    """Validate the grammar here; check dimensions only once its parameters are bound."""
    if isinstance(node, ast.Name):
        if node.id not in tensors:
            raise ValueError(f"unknown tensor {node.id!r}")
    elif isinstance(node, ast.Attribute) and node.attr == "T":
        _validate_expr(node.value, tensors)
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.MatMult, ast.Add, ast.Mult)
    ):
        _validate_expr(node.left, tensors)
        _validate_expr(node.right, tensors)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        op: str = node.func.id
        arity: int | None = _TENSOR_CALLS.get(op)
        if op in COSTS and COSTS[op].elementwise:
            arity = 1
        if len(node.args) != arity or node.keywords:
            raise ValueError(f"unknown operation or wrong argument list: {op}")
        for arg in node.args:
            _validate_expr(arg, tensors)
    else:
        raise ValueError(f"unsupported tensor expression: {type(node).__name__}")


ALGEBRA: Catalog[Mapping[str, Any]] = Catalog("algebra", _policy)
AMPLIFICATION: Catalog[StabilityModel] = Catalog("amplification", _stability)
COSTS: Catalog[NodeCost] = Catalog("egraph_costs", _cost)
TEMPLATES: Catalog[Template] = Catalog("egraphs", _template)


@dataclass(frozen=True, slots=True)
class ScanCost:
    work: Expression
    traffic: Expression
    scratch: Expression
    overhead_us: Expression


def _scan_cost(name: str, row: Mapping[str, Any]) -> ScanCost:
    extra: set[str] = set(row) - {"work", "traffic", "scratch", "overhead_us"}
    if extra:
        raise ValueError(f"unknown scan fields: {sorted(extra)}")
    frame: tuple[str, ...] = ("batch", "length", "hidden", "state", "item")
    if name == "chunked":
        frame += (
            "chunk",
            "blocks",
            "state_tile_cap",
            "launches",
            "step_us",
            "block_overhead_us",
        )
    elif name == "blelloch":
        frame += ("depth", "min_sync_us", "step_us", "sync_factor")
    elif name not in ("sequential", "nonlinear"):
        raise ValueError(f"unknown scan schedule {name!r}")
    return ScanCost(
        compile_expression(row["work"], frame),
        compile_expression(row["traffic"], frame),
        compile_expression(row.get("scratch", 0), frame),
        compile_expression(row.get("overhead_us", 0), frame),
    )


SCAN_COSTS: Catalog[ScanCost] = Catalog("recurrence_costs", _scan_cost)


def api_flag(name: str, explicit: bool | None) -> bool:
    """Resolve Python-only flags while preserving explicit False."""
    return strict_bool(
        settings("discovery_api")[name] if explicit is None else explicit, name
    )


def parse_atomic_dims(value: str) -> list[str]:
    """Read comma-separated labels shared by CLI, MCP and configuration."""
    dims: list[str] = [part.strip() for part in value.split(",") if part.strip()]
    if not all(len(axis) == 1 and axis.isascii() and axis.isalpha() for axis in dims):
        raise ValueError(
            "defaults.discover.atomic_dims expects comma-separated index letters"
        )
    return dims


def configured_atomic_dims() -> tuple[str, ...]:
    return tuple(parse_atomic_dims(settings("discover")["atomic_dims"]))


def validate_catalogs() -> None:
    defaults: Mapping[str, Any] = settings("discovery_api")
    if defaults["preset"] not in TEMPLATES:
        raise ValueError(
            f"unknown defaults.discovery_api.preset: {defaults['preset']!r}"
        )
    if defaults["recurrence_kind"].strip().lower() not in SEMIRING_KINDS:
        raise ValueError(
            f"unknown defaults.discovery_api.recurrence_kind: {defaults['recurrence_kind']!r}"
        )
    if settings("discover")["op_kind"].strip().lower() not in ONLINE_MONOID_OPS:
        raise ValueError("unknown defaults.discover.op_kind")
    configured_atomic_dims()
