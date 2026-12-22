"""Named-axis expression trees, structural traffic estimates and a CPU interpreter."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from ._utils import resolve_gpu, sanitize_json, strict_float, strict_int
from .devices import GPU, dtype_bytes, parse_device_spec

__all__ = [
    "Const", "Var", "IndexVar", "Gather", "Unary", "Binary", "Compare",
    "Select", "Reduce", "Let", "ir_from_dict", "free_indices",
    "output_index_order", "bound_axes", "node_hash", "format_ir", "collect_vars",
    "inline_lets", "canonicalize_cse", "substitute", "alpha_rename_axis",
    "contains_axis", "depends_on_node", "parse_index_expr",
    "find_hbm_bottleneck_tensors", "eval_loop_ir_cpu",
]

_UNARY = frozenset("neg abs exp exp2 log sqrt rsqrt sin cos tanh sigmoid relu silu gelu square".split())
_BINARY = frozenset("add sub mul div max min pow".split())
_REDUCE = frozenset("sum max min prod".split())
_CMP = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}
_ARITH = {"+": "add", "-": "sub", "*": "mul", "/": "div", "**": "pow"}
_SYMBOL = {v: k for k, v in {**_CMP, **_ARITH}.items()}
_NAME = re.compile(r"[A-Za-z_]\w*")


def _identifier(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


class IRNode:
    def __post_init__(self):
        for field in fields(self):
            key = field.name
            val = getattr(self, key)
            if key == "op":
                if not isinstance(val, str) or val not in _OPS[type(self)]:
                    raise ValueError(f"Invalid {type(self).__name__} operation {val!r}")
            elif key == "indices":
                if not isinstance(val, (list, tuple)):
                    raise ValueError("indices must be a sequence of names")
                object.__setattr__(self, key, tuple(map(_identifier, val)))
            elif key == "axis" and isinstance(self, Gather):
                axis = strict_int(val, key, min_val=0, max_val=len(self.indices))
                object.__setattr__(self, key, axis)
            elif key in ("name", "axis"):
                _identifier(val)
            elif not isinstance(val, IRNode):
                raise ValueError(f"{key} must be an IR node")

    def to_dict(self) -> dict:
        result = {"type": type(self).__name__}
        for key, val in vars(self).items():
            if isinstance(val, IRNode):
                val = val.to_dict()
            elif isinstance(val, tuple):
                val = list(val)
            elif isinstance(val, float) and math.isinf(val):
                val = str(val)
            result[key] = val
        return result


@dataclass(frozen=True)
class Const(IRNode):
    value: float

    def __post_init__(self):
        v = self.value
        if not (isinstance(v, float) and math.isinf(v)):
            v = strict_float(v, "value")
        object.__setattr__(self, "value", float(v))


@dataclass(frozen=True)
class Var(IRNode):
    name: str
    indices: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndexVar(IRNode):
    name: str


@dataclass(frozen=True)
class Gather(IRNode):
    name: str
    gather_idx: IRNode
    indices: tuple[str, ...] = ()
    axis: int = 0


@dataclass(frozen=True)
class Unary(IRNode):
    op: str
    arg: IRNode


@dataclass(frozen=True)
class Binary(IRNode):
    op: str
    lhs: IRNode
    rhs: IRNode


@dataclass(frozen=True)
class Compare(IRNode):
    op: str
    lhs: IRNode
    rhs: IRNode


@dataclass(frozen=True)
class Select(IRNode):
    cond: IRNode
    true_val: IRNode
    false_val: IRNode


@dataclass(frozen=True)
class Reduce(IRNode):
    op: str
    axis: str
    body: IRNode


@dataclass(frozen=True)
class Let(IRNode):
    name: str
    value: IRNode
    body: IRNode


_OPS = {Unary: _UNARY, Binary: _BINARY, Compare: _CMP.values(), Reduce: _REDUCE}
_TYPES = {cls.__name__: cls for cls in
          (Const, Var, IndexVar, Gather, Unary, Binary, Compare, Select, Reduce, Let)}


def ir_from_dict(data: dict) -> IRNode:
    if not isinstance(data, dict) or data.get("type") not in _TYPES:
        raise ValueError("Unknown IR node")
    cls = _TYPES[data["type"]]
    args = {k: ir_from_dict(v) if isinstance(v, dict) else v
            for k, v in data.items() if k != "type"}
    if cls is Const and args.get("value") in ("inf", "-inf"):
        args["value"] = float(args["value"])
    return cls(**args)


def _children(node):
    return (v for v in vars(node).values() if isinstance(v, IRNode))


def _map(node, fn):
    updates = {k: fn(v) for k, v in vars(node).items() if isinstance(v, IRNode)}
    return replace(node, **updates) if updates else node


def _walk(node):
    yield node
    for child in _children(node):
        yield from _walk(child)


def inline_lets(node) -> IRNode:
    """Resolve lexical names once. Indexed references use the definition's named axes."""
    def visit(n, env):
        if isinstance(n, Let):
            value = visit(n.value, env)
            return visit(n.body, {**env, n.name: value})
        if isinstance(n, Var) and n.name in env:
            return env[n.name]
        return _map(n, lambda child: visit(child, env))

    return visit(node, {}) if any(isinstance(n, Let) for n in _walk(node)) else node


def _order(n):
    if isinstance(n, Var):
        axes = n.indices
    elif isinstance(n, IndexVar):
        axes = (n.name,)
    elif isinstance(n, Gather):
        axes = n.indices[:n.axis] + _order(n.gather_idx) + n.indices[n.axis:]
    elif isinstance(n, Reduce):
        axes = tuple(a for a in _order(n.body) if a != n.axis)
    else:
        axes = (a for child in _children(n) for a in _order(child))
    return tuple(dict.fromkeys(axes))


def output_index_order(node) -> tuple[str, ...]:
    return _order(inline_lets(node))


def free_indices(node) -> frozenset[str]:
    return frozenset(output_index_order(node))


def bound_axes(node) -> frozenset[str]:
    return frozenset(n.axis for n in _walk(node) if isinstance(n, Reduce))


def contains_axis(node, axis: str) -> bool:
    return axis in free_indices(node) or axis in bound_axes(node)


def _structure(node):
    return (type(node).__name__, *( _structure(v) if isinstance(v, IRNode) else v
                                  for v in vars(node).values()))


def node_hash(node) -> str:
    return hashlib.sha256(repr(_structure(node)).encode("utf-8")).hexdigest()[:16]


def depends_on_node(root, target_hash: str) -> bool:
    return any(node_hash(n) == target_hash for n in _walk(root))


def collect_vars(node) -> dict[str, tuple[str, ...]]:
    result = {}
    for n in _walk(inline_lets(node)):
        if isinstance(n, (Var, Gather)):
            result.setdefault(n.name, n.indices)
    return result


def alpha_rename_axis(node, old: str, new: str) -> IRNode:
    _identifier(new)
    def rename(a):
        return new if a == old else a

    def visit(n):
        n = _map(n, visit)
        if isinstance(n, (Var, Gather)):
            return replace(n, indices=tuple(map(rename, n.indices)))
        if isinstance(n, IndexVar):
            return IndexVar(rename(n.name))
        if isinstance(n, Reduce):
            return replace(n, axis=rename(n.axis))
        return n
    return visit(node)


def substitute(node, mapping: dict[str, IRNode]) -> IRNode:
    """Simultaneously replace free variable names or structural hashes."""
    if not mapping:
        return node
    key = node_hash(node)
    if key in mapping:
        return mapping[key]
    if isinstance(node, Var):
        return mapping.get(node.name, node)
    if isinstance(node, Let):
        inner = {k: v for k, v in mapping.items() if k != node.name}
        name, body = node.name, node.body
        used = {key for value in inner.values() for key in collect_vars(value)}
        if name in used:
            used.update(n.name for n in _walk(body) if isinstance(n, (Var, Gather, Let)))
            used.update(inner)
            while name in used:
                name += "_"
            def rename(n):
                if isinstance(n, Var) and n.name == node.name:
                    return replace(n, name=name)
                if isinstance(n, Let) and n.name == node.name:
                    return replace(n, value=rename(n.value))
                return _map(n, rename)
            body = rename(body)
        return Let(name, substitute(node.value, mapping), substitute(body, inner))
    return _map(node, lambda n: substitute(n, mapping))


def _graph(root):
    """Count incoming edges once per distinct parent, in child-first order."""
    nodes, refs = {}, Counter()
    def visit(n):
        key = node_hash(n)
        refs[key] += 1
        if key not in nodes:
            for child in _children(n):
                visit(child)
            nodes[key] = n
    visit(root)
    return nodes, refs


def canonicalize_cse(node) -> tuple[IRNode, list[tuple[str, IRNode]]]:
    """Return a rewritten expression and its ordered outer-to-inner bindings."""
    root = inline_lets(node)
    nodes, refs = _graph(root)
    names = set(collect_vars(root))
    bindings, replacements = [], {}
    for key, n in nodes.items():
        if refs[key] > 1 and not isinstance(n, (Const, Var, IndexVar)):
            name = f"_cse{len(bindings)}"
            while name in names:
                name += "_"
            names.add(name)
            bindings.append((name, substitute(n, replacements)))
            replacements[key] = Var(name, _order(n))
    return substitute(root, replacements), bindings


def format_ir(node) -> str:
    f = format_ir
    if isinstance(node, Const):
        return repr(node.value)
    if isinstance(node, IndexVar):
        return node.name
    if isinstance(node, (Var, Gather)):
        indices = list(node.indices)
        if isinstance(node, Gather):
            indices.insert(node.axis, f(node.gather_idx))
        return node.name + ("[" + ", ".join(indices) + "]" if indices else "")
    if isinstance(node, Let):
        return f"{node.name} = {f(node.value)}; {f(node.body)}"
    if isinstance(node, Reduce):
        return f"{node.op}_{node.axis}({f(node.body)})"
    if isinstance(node, Select):
        return f"where({f(node.cond)}, {f(node.true_val)}, {f(node.false_val)})"
    if isinstance(node, Unary):
        return f"{node.op}({f(node.arg)})"
    a, b = f(node.lhs), f(node.rhs)
    if node.op in _SYMBOL:
        return f"({a} {_SYMBOL[node.op]} {b})"
    return f"{node.op}({a}, {b})"


_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_TOKEN = re.compile(rf"{_NUMBER}|{_NAME.pattern}|\*\*|<=|>=|==|!=|[-+*/<>=,;()[\]]|\s+")


class _Parser:
    def __init__(self, expr):
        self.tokens = []
        self.names = set()
        pos = 0
        while pos < len(expr):
            match = _TOKEN.match(expr, pos)
            if not match:
                raise ValueError(f"Unexpected character at offset {pos}")
            if not match[0].isspace():
                self.tokens.append(match[0])
            pos = match.end()
        self.tokens.extend(["", ""])
        self.pos = 0

    @property
    def token(self):
        return self.tokens[self.pos]

    def take(self, expected=None):
        token = self.token
        if not token or (expected is not None and token != expected):
            raise ValueError(f"Expected {expected or 'expression'}, got {token!r}")
        self.pos += 1
        return token

    def accept(self, token):
        if self.token != token:
            return False
        self.take()
        return True

    def parse(self):
        bindings = []
        while self.tokens[self.pos + 1] == "=":
            name = _identifier(self.take())
            self.take("=")
            bindings.append((name, self.expression()))
            self.take(";")
            self.names.add(name)
        result = self.expression()
        if self.token:
            raise ValueError(f"Unexpected token {self.token!r}")
        for name, value in reversed(bindings):
            result = Let(name, value, result)
        return result

    def as_index(self, n):
        if isinstance(n, Var) and not n.indices and n.name not in self.names:
            return IndexVar(n.name)
        return _map(n, self.as_index)

    def expression(self):
        lhs = self.additive()
        if self.token in _CMP:
            op = _CMP[self.take()]
            return Compare(op, self.as_index(lhs), self.as_index(self.additive()))
        return lhs

    def additive(self):
        n = self.product()
        while self.token in ("+", "-"):
            n = Binary(_ARITH[self.take()], n, self.product())
        return n

    def product(self):
        n = self.factor()
        while self.token in ("*", "/"):
            n = Binary(_ARITH[self.take()], n, self.factor())
        return n

    def factor(self):
        if self.accept("-"):
            arg = self.factor()
            return Const(-arg.value) if isinstance(arg, Const) else Unary("neg", arg)
        if self.accept("+"):
            return self.factor()
        n = self.atom()
        if self.accept("**"):
            n = Binary("pow", n, self.factor())
        return n

    def atom(self):
        if self.accept("("):
            n = self.expression()
            self.take(")")
            return n
        name = self.take()
        if name == "inf":
            return Const(math.inf)
        if re.fullmatch(_NUMBER, name):
            return Const(strict_float(float(name), "literal"))
        _identifier(name)
        if self.accept("["):
            indices, indirect = [], None
            while True:
                item = self.expression()
                if isinstance(item, Var) and not item.indices and item.name not in self.names:
                    indices.append(item.name)
                elif indirect is None:
                    indirect = (item, len(indices))
                else:
                    raise ValueError("Only one indirect axis per tensor is supported")
                if not self.accept(","):
                    break
            self.take("]")
            if indirect is None:
                return Var(name, tuple(indices))
            return Gather(name, indirect[0], tuple(indices), indirect[1])
        if not self.accept("("):
            return Var(name)
        prefix, _, suffix = name.partition("_")
        if prefix == "reduce" and suffix in _REDUCE:
            axis = _identifier(self.take())
            self.take(",")
            result = Reduce(suffix, axis, self.expression())
        elif prefix in _REDUCE and suffix:
            result = Reduce(prefix, suffix, self.expression())
        elif name in _UNARY:
            result = Unary(name, self.expression())
        elif name in _BINARY:
            lhs = self.expression()
            self.take(",")
            result = Binary(name, lhs, self.expression())
        elif name == "where":
            cond = self.expression()
            self.take(",")
            yes = self.expression()
            self.take(",")
            result = Select(cond, yes, self.expression())
        else:
            raise ValueError(f"Unknown function {name!r}")
        self.take(")")
        return result


def parse_index_expr(expr: str) -> IRNode:
    if not isinstance(expr, str):
        raise ValueError("Expected an expression string")
    return _Parser(expr).parse()


def _dimensions(root, dim_sizes):
    if not isinstance(dim_sizes, Mapping):
        raise ValueError("dim_sizes must map axis names to positive integers")
    sizes = {_identifier(k): strict_int(v, f"dim_sizes[{k!r}]", min_val=1)
             for k, v in dim_sizes.items()}
    missing = (free_indices(root) | bound_axes(root)) - sizes.keys()
    if missing:
        raise ValueError(f"Missing dimensions for {sorted(missing)}")
    return sizes


def find_hbm_bottleneck_tensors(ir, dim_sizes, gpu="h100", *, dtype="bf16") -> dict[str, Any]:
    """Estimate one write and one read per consumer for shared arrays.

    The streamed baseline counts each input once and the output once. For
    indirect loads the source extent is unknown, so count the accessed slice
    per index, without assuming any cache reuse between those indices.
    """
    sizes = _dimensions(ir, dim_sizes)
    if isinstance(gpu, str):
        gpu, count = parse_device_spec(gpu)
        if count != 1:
            raise ValueError("Expected a single GPU")
    device = resolve_gpu(gpu)
    capacity = device.sm_sram_bytes
    width = dtype_bytes(dtype)
    root = inline_lets(ir)
    out = _order(root)
    nodes, refs = _graph(root)

    def volume(axes):
        return width * math.prod(sizes[a] for a in axes)

    inputs = {}
    passes = defaultdict(list)
    for key, n in nodes.items():
        if isinstance(n, (Var, Gather)):
            axes = n.indices if isinstance(n, Var) else _order(n)
            inputs[n.name] = max(inputs.get(n.name, 0), volume(axes))
        elif isinstance(n, Reduce):
            passes[n.axis].append(key)

    shared = defaultdict(list)
    materialized = []
    extra = 0
    for key, n in nodes.items():
        if refs[key] < 2 or isinstance(n, (Const, Var, IndexVar)):
            continue
        axes = _order(n)
        candidates = [a for a in axes if a in passes and a not in out]
        if not candidates:
            continue
        size = volume(axes)
        entry = {"hash": key, "indices": axes, "bytes": size, "ref_count": refs[key]}
        materialized.append(entry)
        extra += size * (1 + refs[key])
        for a in candidates:
            shared[a].append(entry)

    bottlenecks = []
    for axis, entries in shared.items():
        peak = max(e["bytes"] for e in entries)
        bottlenecks.append({
            "axis": axis, "peak_intermediate_bytes": peak,
            "n_reduction_passes": len(passes[axis]),
            "shared_term_hashes": [e["hash"] for e in entries],
            "exceeds_sm_sram": peak > capacity,
            "passes_over_axis": passes[axis],
        })
    bottlenecks.sort(key=lambda item: (-item["peak_intermediate_bytes"], item["axis"]))
    input_bytes, output_bytes = sum(inputs.values()), volume(out)
    ideal = input_bytes + output_bytes
    return sanitize_json({
        "out_indices": out, "input_bytes": input_bytes, "output_bytes": output_bytes,
        "ideal_streamed_hbm_bytes": ideal, "naive_hbm_bytes": ideal + extra,
        "hbm_gap_x": (ideal + extra) / ideal, "sram_bytes_per_sm": capacity,
        "materialized_intermediates": materialized, "bottleneck_axes": bottlenecks,
    })


def eval_loop_ir_cpu(ir, inputs, dim_sizes) -> Any:
    """Interpret each subexpression on its own ordered set of named axes."""
    import torch

    sizes = _dimensions(ir, dim_sizes)
    root = inline_lets(ir)
    cache = {}
    unary = {op: getattr(torch, op) for op in _UNARY - {"square", "silu", "gelu"}}
    unary.update(square=torch.square, silu=torch.nn.functional.silu,
                 gelu=torch.nn.functional.gelu)
    binary = {"add": torch.add, "sub": torch.sub, "mul": torch.mul,
              "div": torch.div, "pow": torch.pow, "max": torch.maximum,
              "min": torch.minimum}
    reductions = {"sum": torch.sum, "max": torch.amax, "min": torch.amin,
                  "prod": torch.prod}

    def shape(axes):
        return tuple(sizes[a] for a in axes)

    def align(value, source, dest):
        if source == dest:
            return value
        permutation = [source.index(a) for a in dest if a in source]
        return value.permute(permutation).reshape(
            tuple(sizes[a] if a in source else 1 for a in dest)
        )

    def load(n, axes, integer):
        if n.name not in inputs:
            raise ValueError(f"Missing input {n.name!r}")
        tensor = torch.as_tensor(inputs[n.name], device="cpu")
        actual = tuple(tensor.shape)
        indirect = isinstance(n, Gather)
        direct_shape = actual[:n.axis] + actual[n.axis + 1:] if indirect else actual
        if direct_shape != shape(n.indices) or len(actual) != len(n.indices) + int(indirect):
            raise ValueError(f"Invalid shape {actual} for {format_ir(n)} with dimensions {sizes}")
        if integer:
            if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
                raise ValueError("Indirect indices must have integer dtype")
            tensor = tensor.long()
        else:
            tensor = tensor.float()
        if not indirect and axes == n.indices:
            return tensor
        # Advanced indexing also handles diagonals and shared direct/indirect axes.
        coords = [align(torch.arange(sizes[a], device="cpu"), (a,), axes)
                  for a in n.indices]
        if indirect:
            idx = evaluate(n.gather_idx, True)
            if (idx < 0).any() or (idx >= actual[n.axis]).any():
                raise ValueError(f"Index out of bounds for {n.name}")
            coords.insert(n.axis, align(idx, _order(n.gather_idx), axes))
        return tensor[tuple(coords)]

    def evaluate(n, integer=False):
        key = (n, integer)
        if key in cache:
            return cache[key]
        axes = _order(n)
        dtype = torch.long if integer else torch.float32

        def operand(child):
            return align(evaluate(child, integer), _order(child), axes)

        if isinstance(n, Const):
            if integer and not n.value.is_integer():
                raise ValueError("Expected an integer index")
            value = torch.tensor(n.value, device="cpu", dtype=dtype)
        elif isinstance(n, IndexVar):
            value = torch.arange(sizes[n.name], device="cpu", dtype=dtype)
        elif isinstance(n, (Var, Gather)):
            value = load(n, axes, integer)
        elif isinstance(n, Reduce):
            source = _order(n.body)
            body = evaluate(n.body, integer)
            if n.axis not in source:
                source += (n.axis,)
                body = body.unsqueeze(-1).expand(shape(source))
            value = reductions[n.op](body, dim=source.index(n.axis))
        elif isinstance(n, Unary):
            value = unary[n.op](operand(n.arg))
        elif isinstance(n, Binary):
            value = binary[n.op](operand(n.lhs), operand(n.rhs))
        elif isinstance(n, Compare):
            value = getattr(torch, n.op)(operand(n.lhs), operand(n.rhs))
        elif isinstance(n, Select):
            cond = align(evaluate(n.cond), _order(n.cond), axes)
            value = torch.where(cond.bool(), operand(n.true_val), operand(n.false_val))
        else:
            raise ValueError(f"Unexpected node {n!r}")
        if integer and value.is_floating_point():
            raise ValueError("Expected an integer index expression")
        cache[key] = value.to(dtype=dtype)
        return cache[key]

    return evaluate(root)
