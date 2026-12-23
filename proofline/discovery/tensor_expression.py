"""Source-ordered tensor expressions at the native discovery boundary."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from proofline._native import equality
from proofline._utils import strict_int as _strict_int
from proofline.discovery.policies import COSTS


@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass
class EClassMeta:
    shape: tuple[int, ...]
    is_const: bool = False
    label: str = ""


@dataclass(frozen=True, slots=True)
class TensorExpression:
    nodes: list[ENode]
    metadata: list[EClassMeta]
    root: int

    def render(self, fold: bool) -> str:
        return _format_egraph_expr(self.metadata, self.root, self.nodes, fold)

    @classmethod
    def from_selection(
        cls, result: equality.Discovery, tensors: Mapping[str, Mapping[str, Any]]
    ) -> TensorExpression:
        nodes: list[ENode] = []
        metadata: list[EClassMeta] = []
        for op, children, symbol, shape, constant in result.terms:
            attrs: tuple[tuple[str, Any], ...] = (("name", symbol),) if symbol else ()
            nodes.append(ENode(op, children, attrs))
            label: str = tensors[symbol].get("label", symbol) if symbol else ""
            metadata.append(EClassMeta(shape, constant, label))
        return cls(nodes, metadata, result.root)


def parse_expression(
    expr: str,
    tensors: Mapping[str, Mapping[str, Any]],
    attributes: Mapping[str, Any] | None,
    allow_strassen: bool,
) -> TensorExpression:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("expr must be a non-empty tensor expression string")
    if not isinstance(tensors, Mapping) or (not tensors and not attributes):
        raise ValueError(
            "tensors must be a non-empty mapping of symbol -> {'shape': [...], 'const': bool}"
        )
    try:
        tree: ast.expr = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid tensor expression syntax: {exc}") from exc
    # Lower the source exactly once. Native discovery owns hash-consing and
    # class identities; these slots only preserve source evaluation order.
    nodes: list[ENode] = []
    metadata: list[EClassMeta] = []
    leaf_ids: dict[str, int] = {}

    def append(node: ENode, meta: EClassMeta) -> int:
        nodes.append(node)
        metadata.append(meta)
        return len(nodes) - 1

    sym: str
    spec: Mapping[str, Any]
    for sym, spec in tensors.items():
        if not isinstance(sym, str) or not sym.isidentifier():
            raise ValueError(f"Invalid tensor symbol {sym!r}")
        if not isinstance(spec, Mapping) or "shape" not in spec:
            raise ValueError(f"tensors[{sym!r}] must be a dict with 'shape'")
        raw_shp: Any = spec["shape"]
        if not isinstance(raw_shp, (list, tuple)) or not raw_shp:
            raise ValueError(
                f"tensors[{sym!r}]['shape'] must be a non-empty list of ints"
            )
        shp: tuple[int, ...] = tuple(
            _strict_int(d, f"tensors[{sym!r}].shape", min_val=1) for d in raw_shp
        )
        is_c: bool = bool(spec.get("const", False))
        op_leaf: str = "scalar" if shp == (1,) else ("param" if is_c else "var")
        leaf_ids[sym] = append(
            ENode(op_leaf, (), (("name", sym),)),
            EClassMeta(shp, is_const=is_c, label=spec.get("label", sym)),
        )

    def _build(node: ast.AST) -> int:
        if isinstance(node, ast.Name):
            if node.id not in leaf_ids:
                raise ValueError(
                    f"Unknown symbol {node.id!r} in expr; declare it in tensors"
                )
            return leaf_ids[node.id]
        if isinstance(node, ast.Attribute) and node.attr == "T":
            inner: int = _build(node.value)
            sh: tuple[int, ...] = metadata[inner].shape
            if len(sh) < 2:
                raise ValueError(f"Transpose .T requires rank >= 2, got shape {sh}")
            tsh: tuple[int, ...] = sh[:-2] + (sh[-1], sh[-2])
            return append(
                ENode("transpose", (inner,)),
                EClassMeta(tsh, is_const=metadata[inner].is_const),
            )
        if isinstance(node, ast.BinOp):
            l_id: int = _build(node.left)
            r_id: int = _build(node.right)
            sl, sr = metadata[l_id].shape, metadata[r_id].shape
            is_c: bool = metadata[l_id].is_const and metadata[r_id].is_const
            if isinstance(node.op, ast.MatMult):
                if len(sl) < 2 or len(sr) < 2 or sl[-1] != sr[-2]:
                    raise ValueError(f"Incompatible matmul shapes {sl} @ {sr}")
                bl, br = sl[:-2], sr[:-2]
                if bl and br and bl != br:
                    raise ValueError(
                        f"Incompatible batched matmul prefix shapes {sl} @ {sr}"
                    )
                b_pref: tuple[int, ...] = bl if len(bl) >= len(br) else br
                osh: tuple[int, ...] = b_pref + (sl[-2], sr[-1])
                flags: tuple[tuple[str, bool], ...] = (
                    (("allow_strassen", True),) if allow_strassen else ()
                )
                return append(
                    ENode("matmul", (l_id, r_id), flags), EClassMeta(osh, is_const=is_c)
                )
            if isinstance(node.op, ast.Add):
                if sl != sr:
                    raise ValueError(f"Incompatible add shapes {sl} + {sr}")
                return append(ENode("add", (l_id, r_id)), EClassMeta(sl, is_const=is_c))
            if isinstance(node.op, ast.Mult):
                if sl == (1,):
                    return append(
                        ENode("scale", (l_id, r_id)), EClassMeta(sr, is_const=is_c)
                    )
                if sr == (1,):
                    return append(
                        ENode("scale", (r_id, l_id)), EClassMeta(sl, is_const=is_c)
                    )
                raise ValueError(
                    f"Unsupported non-scalar '*' between shapes {sl} and {sr}; use scalar (1,) for Scale"
                )
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.keywords:
                raise ValueError(
                    "Tensor expression calls accept positional arguments only"
                )
            fn: str = node.func.id
            args_ids: list[int] = [_build(a) for a in node.args]
            if fn in COSTS and COSTS[fn].elementwise and len(args_ids) == 1:
                return append(
                    ENode(fn, tuple(args_ids)), EClassMeta(metadata[args_ids[0]].shape)
                )
            if fn == "Kronecker" and len(args_ids) == 3:
                a, b, x = (metadata[idx].shape for idx in args_ids)
                if len(a) != 2 or len(b) != 2 or x != (b[1], a[1]):
                    raise ValueError(
                        f"Kronecker(A, B, X) requires compatible matrices, got {a}, {b}, {x}"
                    )
                return append(
                    ENode("kronecker_dense", tuple(args_ids)),
                    EClassMeta((a[0] * b[0], 1)),
                )
            if fn == "RMSNorm" and len(args_ids) == 2:
                sx, sg = metadata[args_ids[0]].shape, metadata[args_ids[1]].shape
                if len(sx) < 2 or sg != (sx[-1],):
                    raise ValueError(
                        f"RMSNorm(X, g) expects rank>=2 X and g shape ({sx[-1] if sx else '?'},), got {sx}, {sg}"
                    )
                return append(
                    ENode("rmsnorm", tuple(args_ids), (("has_gamma", True),)),
                    EClassMeta(sx, is_const=False),
                )
            if fn == "LayerNorm" and len(args_ids) == 3:
                sx, sg, sb = (
                    metadata[args_ids[0]].shape,
                    metadata[args_ids[1]].shape,
                    metadata[args_ids[2]].shape,
                )
                if len(sx) < 2 or sg != (sx[-1],) or sb not in ((sx[-1],), (1, sx[-1])):
                    raise ValueError(
                        f"LayerNorm(X, g, b) expects rank>=2 X and (D,) affine weights, got {sx}, {sg}, {sb}"
                    )
                return append(
                    ENode("layernorm", tuple(args_ids), (("has_affine", True),)),
                    EClassMeta(sx, is_const=False),
                )
            if fn == "Softmax" and len(args_ids) == 1:
                return append(
                    ENode("softmax", (args_ids[0],)),
                    EClassMeta(metadata[args_ids[0]].shape, is_const=False),
                )
            if fn == "Scale" and len(args_ids) == 2:
                if metadata[args_ids[0]].shape != (1,):
                    raise ValueError(
                        f"Scale(s, A) expects scalar s shape (1,), got {metadata[args_ids[0]].shape}"
                    )
                return append(
                    ENode("scale", (args_ids[0], args_ids[1])),
                    EClassMeta(
                        metadata[args_ids[1]].shape,
                        is_const=(
                            metadata[args_ids[0]].is_const
                            and metadata[args_ids[1]].is_const
                        ),
                    ),
                )
            raise ValueError(f"Unsupported call {fn}({len(args_ids)} args)")
        raise ValueError(f"Unsupported AST construct {type(node).__name__} in expr")

    root: int
    if attributes:
        shape: tuple[int, ...]
        if expr == "woodbury_dense_solve":
            shape = (attributes["d"], 1)
        elif expr == "conv2d_direct":
            shape = (
                attributes["b"],
                attributes["cout"],
                attributes["h"],
                attributes["w"],
            )
        else:
            shape = (attributes["rows"],)
        root = append(ENode(expr, (), tuple(attributes.items())), EClassMeta(shape))
    else:
        root = _build(tree)
    return TensorExpression(nodes, metadata, root)


def _format_egraph_expr(
    metadata: list[EClassMeta],
    cid: int,
    best_node: list[ENode],
    fold: bool,
    depth: int = 0,
) -> str:
    if depth > 12:
        return "..."
    n: ENode = best_node[cid]
    m: EClassMeta = metadata[cid]
    if n.op in ("var", "param", "scalar"):
        return m.label or f"{n.op}{m.shape}"
    ch: list[str] = [
        _format_egraph_expr(metadata, c, best_node, fold, depth + 1) for c in n.children
    ]
    tag: str = "[const-fold]" if fold and m.is_const else ""
    if n.op == "matmul":
        return f"({ch[0]} @ {ch[1]}){tag}"
    if n.op == "strassen_matmul":
        return f"Strassen({ch[0]}, {ch[1]})"
    if n.op == "transpose":
        return f"{ch[0]}^T"
    if n.op == "add":
        return f"({ch[0]} + {ch[1]}){tag}"
    if n.op == "bias_add":
        return f"({ch[0]} + {ch[1]})"
    if n.op == "scale":
        return f"({ch[0]} * {ch[1]}){tag}"
    if n.op == "scale_rows":
        return f"diag({ch[0]}) @ {ch[1]}{tag}"
    if n.op == "rmsnorm":
        return (
            f"RMSNorm({ch[0]}, gamma={ch[1]})"
            if len(ch) == 2
            else f"RMSNormUnit({ch[0]})"
        )
    if n.op == "layernorm":
        return (
            f"LayerNorm({ch[0]}, gamma={ch[1]}, beta={ch[2]})"
            if len(ch) == 3
            else f"LayerNormUnit({ch[0]})"
        )
    if n.op == "softmax":
        return f"Softmax({ch[0]})"
    if n.op == "kronecker_dense":
        return f"({ch[0]} ⊗ {ch[1]}) vec({ch[2]})"
    if n.op == "kronecker_vec_fast":
        return f"vec({ch[1]} @ {ch[2]} @ {ch[0]}^T)"
    if n.op == "woodbury_dense_solve":
        return "(D + U V^T)^(-1) b  [dense O(d^3)]"
    if n.op == "woodbury_factored_solve":
        return "D^(-1)b - D^(-1)U(I + V^T D^(-1)U)^(-1)V^T D^(-1)b  [Woodbury O(dr^2)]"
    return f"{n.op}({', '.join(ch)})"
