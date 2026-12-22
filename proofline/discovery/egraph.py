"""Tensor e-graph and a single lowering path for custom and packaged expressions."""

from __future__ import annotations

import ast
import math
import random
from dataclasses import dataclass
from functools import cache
from typing import Any, Mapping

from proofline._compat import publish_records
from proofline._native.hardware import score
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.kernel_forge import plan_launch_strategy
from proofline.config import current_config, settings
from proofline.discovery.policies import (
    ALGEBRA,
    COSTS,
    TEMPLATES,
    NodeCost,
    Template,
    api_flag,
)
from proofline.discovery.stability import (
    _norm_dtype,
    _resolve_gpu,
    check_algebraic_stability,
)
from proofline.discovery.witnesses import _run_pure_python_schwartz_zippel
from proofline.hardware.devices import GPU, dtype_bytes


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


class TensorEGraph:
    """Minimal, exact pure-Python E-Graph (Union-Find + Hashcons + E-Classes) for tensor expressions."""

    def __init__(self, *, max_nodes: int | None = None) -> None:
        self.max_nodes: int = ALGEBRA["egraph"]["max_nodes"] if max_nodes is None else int(max_nodes)
        self._parent: list[int] = []
        self._classes: dict[int, set[ENode]] = {}
        self._meta: dict[int, EClassMeta] = {}
        self._hashcons: dict[ENode, int] = {}
        self._total_nodes: int = 0

    def find(self, eid: int) -> int:
        if eid < 0 or eid >= len(self._parent):
            raise ValueError(f"Invalid e-class id {eid} (valid 0..{len(self._parent) - 1})")
        root = eid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[eid] != root:
            nxt = self._parent[eid]
            self._parent[eid] = root
            eid = nxt
        return root

    def _canonicalize_node(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children), node.attrs)

    def add(self, node: ENode, meta: EClassMeta) -> int:
        cn = self._canonicalize_node(node)
        existing = self._hashcons.get(cn)
        if existing is not None:
            r = self.find(existing)
            if meta.is_const and not self._meta[r].is_const:
                self._meta[r] = EClassMeta(
                    self._meta[r].shape, is_const=True, label=self._meta[r].label or meta.label
                )
            return r
        if self._total_nodes >= self.max_nodes:
            # Soft cap: avoid blowing up memory; still return existing class if available
            return -1
        eid = len(self._parent)
        self._parent.append(eid)
        self._classes[eid] = {cn}
        self._meta[eid] = meta
        self._hashcons[cn] = eid
        self._total_nodes += 1
        return eid

    def union(self, id1: int, id2: int) -> int:
        if id1 < 0 or id2 < 0:
            return max(id1, id2)
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        if len(self._classes[r1]) < len(self._classes[r2]):
            r1, r2 = r2, r1
        self._parent[r2] = r1
        self._classes[r1] |= self._classes.pop(r2)
        m1, m2 = self._meta[r1], self._meta.pop(r2)
        self._meta[r1] = EClassMeta(
            shape=m1.shape,
            is_const=(m1.is_const or m2.is_const),
            label=m1.label or m2.label,
        )
        return r1

    def rebuild(self) -> None:
        """Restore hashcons congruence invariant after unions."""
        changed = True
        while changed:
            changed = False
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid in list(self._classes.keys()):
                root = self.find(cid)
                if root != cid:
                    continue
                new_nodes: set[ENode] = set()
                for n in list(self._classes[root]):
                    cn = self._canonicalize_node(n)
                    new_nodes.add(cn)
                    prev = new_hc.get(cn)
                    if prev is not None and self.find(prev) != root:
                        merges.append((prev, root))
                    else:
                        new_hc[cn] = root
                self._classes[root] = new_nodes
            self._hashcons = new_hc
            for a, b in merges:
                if self.find(a) != self.find(b):
                    self.union(a, b)
                    changed = True

    def meta(self, eid: int) -> EClassMeta:
        return self._meta[self.find(eid)]

    def nodes(self, eid: int) -> set[ENode]:
        return self._classes[self.find(eid)]

    def all_roots(self) -> list[int]:
        return sorted(self._classes.keys())

    def num_classes(self) -> int:
        return len(self._classes)

    def num_nodes(self) -> int:
        return sum(len(v) for v in self._classes.values())


def _enode_self_metrics(
    eg: TensorEGraph,
    cid: int,
    node: ENode,
    b_elem: float,
    eval_mode: bool,
) -> tuple[float, float, int, str, dict[str, Any]]:
    """Bind shape metadata to a configured cost, leaving arithmetic to the VM."""
    output: EClassMeta = eg.meta(cid)
    op: str = node.op
    if op in ("var", "param", "scalar", "transpose"):
        return 0.0, 0.0, 0, "direct", {}
    # Pre-fold constants once during inference. Consumers charge the reads.
    if eval_mode and output.is_const and op in ("matmul", "add", "scale", "scale_rows", "concat"):
        return 0.0, 0.0, 0, "direct", {}

    recipe: NodeCost = COSTS[op]
    attrs: dict[str, Any] = node.attr_dict()
    shape: tuple[int, ...] = output.shape
    values: dict[str, float] = {"item": b_elem, "out": math.prod(shape), "width": shape[-1]}
    stability: dict[str, Any] = {}
    if op in ("matmul", "strassen_matmul"):
        lhs: tuple[int, ...] = eg.meta(node.children[0]).shape
        rhs: tuple[int, ...] = eg.meta(node.children[1]).shape
        values.update(
            batch=math.prod(shape[:-2]),
            m=lhs[-2],
            k=lhs[-1],
            n=rhs[-1],
            left=math.prod(lhs),
            right=math.prod(rhs),
            leaf_size=ALGEBRA["egraph"]["strassen_leaf_size"],
        )
        stability["matrix_size"] = max(lhs[-2], lhs[-1], rhs[-1])
    elif op == "bias_add":
        values["fused"] = eval_mode and eg.meta(node.children[1]).is_const
    elif op in ("rmsnorm", "layernorm"):
        values["affine"] = attrs.get("has_gamma", attrs.get("has_affine", True))
    elif op in ("kronecker_dense", "kronecker_vec_fast"):
        p, q = eg.meta(node.children[0]).shape
        r, s = eg.meta(node.children[1]).shape
        values.update(p=p, q=q, r=r, s=s)
        stability["matrix_size"] = max(p * r, q * s) if op == "kronecker_dense" else max(p, q, r, s)
    elif op in ("woodbury_dense_solve", "woodbury_factored_solve"):
        values.update(attrs)
        stability.update(matrix_size=attrs["d"], condition_number=attrs["kappa"])
    elif op.startswith("conv2d_") and not recipe.elementwise:
        values.update(attrs)
        area: int = attrs["h"] * attrs["w"]
        stability["matrix_size"] = max(area, 4) if op == "conv2d_fft" else area
    elif op.startswith("variance_") and not recipe.elementwise:
        values.update(attrs)
        stability["mean_to_std_ratio"] = attrs["mean_to_std_ratio"]
    work, traffic, kernels = recipe.evaluate(values)
    return work, traffic, kernels, attrs.get("alg_tag", recipe.algorithm), stability


def _saturate_tensor_egraph(eg: TensorEGraph, *, max_iters: int) -> int:
    """Apply exact algebraic rewrite rules until saturation or budget cap. Returns rule applications."""
    policy: Mapping[str, Any] = ALGEBRA["egraph"]
    enabled: frozenset[str] = frozenset(policy["enabled_rules"])
    total_applied = 0
    for _ in range(max_iters):
        before_n = eg.num_nodes()
        before_c = eg.num_classes()
        to_add_union: list[tuple[int, ENode, EClassMeta]] = []

        for cid in eg.all_roots():
            cm = eg.meta(cid)
            for node in list(eg.nodes(cid)):
                # Rule 1: Transpose(MatMul(A, B)) -> MatMul(Transpose(B), Transpose(A))
                if "transpose_matmul" in enabled and node.op == "transpose" and len(node.children) == 1:
                    inner = eg.find(node.children[0])
                    for in_n in list(eg.nodes(inner)):
                        if in_n.op == "matmul" and len(in_n.children) == 2:
                            a_id, b_id = in_n.children
                            sa, sb = eg.meta(a_id).shape, eg.meta(b_id).shape
                            at_shape = sa[:-2] + (sa[-1], sa[-2])
                            bt_shape = sb[:-2] + (sb[-1], sb[-2])
                            bt = eg.add(
                                ENode("transpose", (b_id,)),
                                EClassMeta(bt_shape, is_const=eg.meta(b_id).is_const),
                            )
                            at = eg.add(
                                ENode("transpose", (a_id,)),
                                EClassMeta(at_shape, is_const=eg.meta(a_id).is_const),
                            )
                            if bt >= 0 and at >= 0:
                                to_add_union.append(
                                    (
                                        cid,
                                        ENode("matmul", (bt, at), (("alg_tag", "mla_weight_absorption"),)),
                                        cm,
                                    )
                                )

                # Rule 2: MatMul Associativity (A @ B) @ C <-> A @ (B @ C)
                if node.op == "matmul" and len(node.children) == 2:
                    lhs, rhs = eg.find(node.children[0]), eg.find(node.children[1])
                    for ln in list(eg.nodes(lhs)) if "matmul_reassociate" in enabled else ():
                        if ln.op == "matmul" and len(ln.children) == 2:
                            a_id, b_id = ln.children
                            sb, sc = eg.meta(b_id).shape, eg.meta(rhs).shape
                            if len(sb) == len(sc) and sb[-1] == sc[-2]:
                                bc_shape = sb[:-1] + (sc[-1],)
                                bc_const = eg.meta(b_id).is_const and eg.meta(rhs).is_const
                                bc = eg.add(
                                    ENode("matmul", (b_id, rhs), (("alg_tag", "matmul_reassoc"),)),
                                    EClassMeta(bc_shape, is_const=bc_const),
                                )
                                if bc >= 0:
                                    to_add_union.append(
                                        (
                                            cid,
                                            ENode(
                                                "matmul",
                                                (a_id, bc),
                                                (
                                                    (
                                                        "alg_tag",
                                                        "mla_weight_absorption"
                                                        if bc_const
                                                        else "matmul_reassoc",
                                                    ),
                                                ),
                                            ),
                                            cm,
                                        )
                                    )
                    for rn in list(eg.nodes(rhs)) if "matmul_reassociate" in enabled else ():
                        if rn.op == "matmul" and len(rn.children) == 2:
                            b_id, c_id = rn.children
                            sa, sb = eg.meta(lhs).shape, eg.meta(b_id).shape
                            if len(sa) == len(sb) and sa[-1] == sb[-2]:
                                ab_shape = sa[:-1] + (sb[-1],)
                                ab_const = eg.meta(lhs).is_const and eg.meta(b_id).is_const
                                ab = eg.add(
                                    ENode("matmul", (lhs, b_id), (("alg_tag", "matmul_reassoc"),)),
                                    EClassMeta(ab_shape, is_const=ab_const),
                                )
                                if ab >= 0:
                                    to_add_union.append(
                                        (
                                            cid,
                                            ENode(
                                                "matmul",
                                                (ab, c_id),
                                                (
                                                    (
                                                        "alg_tag",
                                                        "mla_weight_absorption"
                                                        if ab_const
                                                        else "matmul_reassoc",
                                                    ),
                                                ),
                                            ),
                                            cm,
                                        )
                                    )

                    # Rule 2b: Strassen candidate on large square-ish GEMM (let cost + stability gate judge!)
                    sa, sb = eg.meta(lhs).shape, eg.meta(rhs).shape
                    if (
                        "strassen" in enabled
                        and len(sa) == 2
                        and len(sb) == 2
                        and min(sa[0], sa[1], sb[1]) >= policy["strassen_min_size"]
                        and node.attr_dict().get("allow_strassen", False)
                    ):
                        to_add_union.append((cid, ENode("strassen_matmul", (lhs, rhs)), cm))

                # Rule 3: Distributivity X@W1 + X@W2 -> X@(W1 + W2)  (covers LoRA X@W + X@(A@B)!)
                if "distribute" in enabled and node.op == "add" and len(node.children) == 2:
                    c0, c1 = eg.find(node.children[0]), eg.find(node.children[1])
                    for n0 in list(eg.nodes(c0)):
                        if n0.op != "matmul":
                            continue
                        a0, b0 = eg.find(n0.children[0]), eg.find(n0.children[1])
                        for n1 in list(eg.nodes(c1)):
                            if n1.op != "matmul":
                                continue
                            a1, b1 = eg.find(n1.children[0]), eg.find(n1.children[1])
                            if a0 == a1 and eg.meta(b0).shape == eg.meta(b1).shape:
                                w_sum = eg.add(
                                    ENode("add", (b0, b1)),
                                    EClassMeta(
                                        eg.meta(b0).shape,
                                        is_const=(eg.meta(b0).is_const and eg.meta(b1).is_const),
                                    ),
                                )
                                if w_sum >= 0:
                                    to_add_union.append(
                                        (
                                            cid,
                                            ENode("matmul", (a0, w_sum), (("alg_tag", "lora_eval_merge"),)),
                                            cm,
                                        )
                                    )
                            if b0 == b1 and eg.meta(a0).shape == eg.meta(a1).shape:
                                x_sum = eg.add(
                                    ENode("add", (a0, a1)),
                                    EClassMeta(
                                        eg.meta(a0).shape,
                                        is_const=(eg.meta(a0).is_const and eg.meta(a1).is_const),
                                    ),
                                )
                                if x_sum >= 0:
                                    to_add_union.append(
                                        (
                                            cid,
                                            ENode(
                                                "matmul", (x_sum, b0), (("alg_tag", "distributive_factor"),)
                                            ),
                                            cm,
                                        )
                                    )

                # Rule 4: Norm gamma/beta absorption into downstream MatMul/Linear
                if node.op == "matmul" and len(node.children) == 2:
                    lhs, rhs = eg.find(node.children[0]), eg.find(node.children[1])
                    if "absorb_affine" in enabled and eg.meta(rhs).is_const:
                        for ln in list(eg.nodes(lhs)):
                            lad = ln.attr_dict()
                            if ln.op == "rmsnorm" and lad.get("has_gamma", True) and len(ln.children) == 2:
                                x_id, g_id = ln.children
                                if eg.meta(g_id).is_const:
                                    rn_unit = eg.add(
                                        ENode("rmsnorm", (x_id,), (("has_gamma", False),)),
                                        EClassMeta(eg.meta(lhs).shape, is_const=False),
                                    )
                                    w_scaled = eg.add(
                                        ENode("scale_rows", (g_id, rhs)),
                                        EClassMeta(eg.meta(rhs).shape, is_const=True),
                                    )
                                    if rn_unit >= 0 and w_scaled >= 0:
                                        to_add_union.append(
                                            (
                                                cid,
                                                ENode(
                                                    "matmul",
                                                    (rn_unit, w_scaled),
                                                    (("alg_tag", "norm_gamma_absorb"),),
                                                ),
                                                cm,
                                            )
                                        )
                            elif (
                                ln.op == "layernorm" and lad.get("has_affine", True) and len(ln.children) == 3
                            ):
                                x_id, g_id, b_id = ln.children
                                if eg.meta(g_id).is_const and eg.meta(b_id).is_const:
                                    ln_unit = eg.add(
                                        ENode("layernorm", (x_id,), (("has_affine", False),)),
                                        EClassMeta(eg.meta(lhs).shape, is_const=False),
                                    )
                                    w_scaled = eg.add(
                                        ENode("scale_rows", (g_id, rhs)),
                                        EClassMeta(eg.meta(rhs).shape, is_const=True),
                                    )
                                    n_out = eg.meta(rhs).shape[-1]
                                    b_proj = eg.add(
                                        ENode(
                                            "matmul", (b_id, rhs), (("alg_tag", "layernorm_affine_absorb"),)
                                        ),
                                        EClassMeta((1, n_out), is_const=True),
                                    )
                                    if ln_unit >= 0 and w_scaled >= 0 and b_proj >= 0:
                                        ln_mm = eg.add(
                                            ENode(
                                                "matmul",
                                                (ln_unit, w_scaled),
                                                (("alg_tag", "layernorm_affine_absorb"),),
                                            ),
                                            cm,
                                        )
                                        if ln_mm >= 0:
                                            to_add_union.append((cid, ENode("bias_add", (ln_mm, b_proj)), cm))

                # Rule 5: Scalar scaling commutativity: Scale(s, A @ B) <-> Scale(s, A) @ B <-> A @ Scale(s, B)
                if "absorb_scale" in enabled and node.op == "scale" and len(node.children) == 2:
                    s_id, inner = eg.find(node.children[0]), eg.find(node.children[1])
                    for in_n in list(eg.nodes(inner)):
                        if in_n.op == "matmul" and len(in_n.children) == 2:
                            a_id, b_id = in_n.children
                            sa_id = eg.add(
                                ENode("scale", (s_id, a_id)),
                                EClassMeta(
                                    eg.meta(a_id).shape,
                                    is_const=(eg.meta(s_id).is_const and eg.meta(a_id).is_const),
                                ),
                            )
                            sb_id = eg.add(
                                ENode("scale", (s_id, b_id)),
                                EClassMeta(
                                    eg.meta(b_id).shape,
                                    is_const=(eg.meta(s_id).is_const and eg.meta(b_id).is_const),
                                ),
                            )
                            if sa_id >= 0:
                                to_add_union.append(
                                    (
                                        cid,
                                        ENode(
                                            "matmul", (sa_id, b_id), (("alg_tag", "softmax_scale_absorb"),)
                                        ),
                                        cm,
                                    )
                                )
                            if sb_id >= 0:
                                to_add_union.append(
                                    (
                                        cid,
                                        ENode(
                                            "matmul", (a_id, sb_id), (("alg_tag", "softmax_scale_absorb"),)
                                        ),
                                        cm,
                                    )
                                )

                # Rule 6: Structured Fast Algorithms (exact precondition-guarded)
                if "kronecker_vec" in enabled and node.op == "kronecker_dense" and len(node.children) == 3:
                    to_add_union.append((cid, ENode("kronecker_vec_fast", node.children), cm))

                if "woodbury" in enabled and node.op == "woodbury_dense_solve":
                    ad = node.attr_dict()
                    if int(ad.get("r", 0)) > 0 and int(ad.get("r", 0)) < int(ad.get("d", 1)):
                        to_add_union.append(
                            (cid, ENode("woodbury_factored_solve", node.children, node.attrs), cm)
                        )

                if node.op == "conv2d_direct":
                    ad = node.attr_dict()
                    k_sz = int(ad.get("k", 3))
                    if k_sz == 3 and "winograd_f2" in enabled:
                        to_add_union.append(
                            (cid, ENode("conv2d_winograd_f2x2", node.children, node.attrs), cm)
                        )
                    if k_sz == 3 and "winograd_f4" in enabled:
                        to_add_union.append(
                            (cid, ENode("conv2d_winograd_f4x4", node.children, node.attrs), cm)
                        )
                    if "fft" in enabled and k_sz >= policy["fft_min_kernel"]:
                        to_add_union.append((cid, ENode("conv2d_fft", node.children, node.attrs), cm))

                if "welford" in enabled and node.op == "variance_two_pass":
                    to_add_union.append((cid, ENode("variance_welford", node.children, node.attrs), cm))
                if "single_pass_variance" in enabled and node.op == "variance_two_pass":
                    to_add_union.append((cid, ENode("variance_one_pass", node.children, node.attrs), cm))

        for target_cid, new_node, meta in to_add_union:
            nid = eg.add(new_node, meta)
            if nid >= 0:
                if eg.find(nid) != eg.find(target_cid):
                    eg.union(target_cid, nid)
                total_applied += 1
        eg.rebuild()
        if eg.num_nodes() == before_n and eg.num_classes() == before_c:
            break
    return total_applied


def _format_egraph_expr(eg: TensorEGraph, cid: int, best_node: Mapping[int, ENode], depth: int = 0) -> str:
    if depth > 12:
        return "..."
    r = eg.find(cid)
    n = best_node[r]
    m = eg.meta(r)
    if n.op in ("var", "param", "scalar"):
        return m.label or f"{n.op}{m.shape}"
    ch = [_format_egraph_expr(eg, c, best_node, depth + 1) for c in n.children]
    if n.op == "matmul":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} @ {ch[1]}){tag}"
    if n.op == "strassen_matmul":
        return f"Strassen({ch[0]}, {ch[1]})"
    if n.op == "transpose":
        return f"{ch[0]}^T"
    if n.op == "add":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} + {ch[1]}){tag}"
    if n.op == "bias_add":
        return f"({ch[0]} + {ch[1]})"
    if n.op == "scale":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} * {ch[1]}){tag}"
    if n.op == "scale_rows":
        return f"diag({ch[0]}) @ {ch[1]}[const-fold]"
    if n.op == "rmsnorm":
        return f"RMSNorm({ch[0]}, gamma={ch[1]})" if len(ch) == 2 else f"RMSNormUnit({ch[0]})"
    if n.op == "layernorm":
        return (
            f"LayerNorm({ch[0]}, gamma={ch[1]}, beta={ch[2]})" if len(ch) == 3 else f"LayerNormUnit({ch[0]})"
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


def discover_egraph_rewrites(
    preset: str | None = None,
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    eval_mode: bool | None = None,
    verify_numeric: bool | None = None,
    max_rel_error_budget: float | None = None,
    # Optional custom dimensions override
    batch_tokens: int | None = None,
    seq_len: int | None = None,
    hidden_dim: int | None = None,
    latent_dim: int | None = None,
    rank: int | None = None,
    kernel_size: int | None = None,
    mean_to_std_ratio: float | None = None,
) -> dict[str, Any]:
    """Run Tensor E-Graph Equality Saturation + Hardware Cost + Condition-Number Extraction.

    Builds an expression in `TensorEGraph`, saturates exact algebraic identities,
    evaluates EVERY equivalent candidate under target GPU Roofline + Launch cost
    AND numerical condition-number stability, and extracts the provably best safe
    algorithm (explicitly documenting any algebraically cheaper candidates rejected
    for FP16/BF16 instability or hardware slowdown).
    """
    if preset is None:
        preset = settings("discovery_api")["preset"]
    if preset not in TEMPLATES:
        raise ValueError(f"preset must be one of {tuple(TEMPLATES)}, got {preset!r}")
    template: Template = TEMPLATES[preset]
    defaults: Mapping[str, Any] = settings("discover")
    dimensions: dict[str, float] = {
        "batch_tokens": _strict_int(
            defaults["batch_tokens"] if batch_tokens is None else batch_tokens, "batch_tokens", min_val=1
        ),
        "seq_len": _strict_int(defaults["seq_len"] if seq_len is None else seq_len, "seq_len", min_val=1),
        "hidden_dim": _strict_int(
            defaults["hidden"] if hidden_dim is None else hidden_dim, "hidden_dim", min_val=2
        ),
        "latent_dim": _strict_int(
            defaults["latent"] if latent_dim is None else latent_dim, "latent_dim", min_val=1
        ),
        "rank": _strict_int(defaults["rank"] if rank is None else rank, "rank", min_val=1),
        "kernel_size": _strict_int(
            defaults["kernel_size"] if kernel_size is None else kernel_size, "kernel_size", min_val=1
        ),
        "mean_to_std_ratio": _strict_float(
            defaults["mean_to_std"] if mean_to_std_ratio is None else mean_to_std_ratio,
            "mean_to_std_ratio",
            min_val=0.0,
        ),
    }
    tensors: dict[str, Any]
    attributes: dict[str, Any]
    tensors, attributes = template.instantiate(dimensions)
    return _discover(
        template.expr,
        tensors,
        gpu,
        dtype,
        eval_mode,
        verify_numeric,
        max_rel_error_budget,
        preset,
        attributes,
        template.allow_strassen,
    )


def _extract_dag_optimal(
    eg: TensorEGraph,
    root: int,
    baseline_nodes: Mapping[int, ENode],
    dev: GPU,
    dk: str,
    b_elem: float,
    eval_mode: bool,
    tol: float,
) -> tuple[dict[int, Any], list[dict[str, Any]], float, float, float, int]:
    """DAG-aware bottom-up E-Graph cost extraction (deduplicates shared subexpressions & guards stability)."""
    f_eff = float(dev.peak_flops(dk))
    bw = float(dev.BW)

    @cache
    def _eval_plan_cost(fl: float, hbm: float, nk: int) -> float:
        if nk <= 0:
            return 0.0
        exec_us = score(fl, hbm, 0, f_eff, bw, 0) * 1e6
        lp = plan_launch_strategy(
            max(exec_us / float(nk), policy["min_launch_us"]),
            dev,
            num_kernels_in_chain=nk,
            static_shapes=True,
        )
        return float(lp["recommended_wall_us"])

    policy: Mapping[str, Any] = ALGEBRA["egraph"]
    self_cache: dict[tuple[int, ENode], tuple[float, float, int, str, dict[str, Any]]] = {}

    def _self_m(cid_r: int, node: ENode) -> tuple[float, float, int, str, dict[str, Any]]:
        key = (cid_r, node)
        val = self_cache.get(key)
        if val is None:
            fl, hbm, nk, alg_tag, stab_kw = _enode_self_metrics(eg, cid_r, node, b_elem, eval_mode)
            stab = check_algebraic_stability(alg_tag, dk, max_rel_error_budget=tol, **stab_kw)
            val = (fl, hbm, nk, alg_tag, stab)
            self_cache[key] = val
        return val

    # Compute exact deduplicated baseline DAG cost before extraction
    base_seen: set[int] = set()

    def _eval_base_dag(cid_raw: int) -> tuple[float, float, int]:
        r = eg.find(cid_raw)
        if r in base_seen:
            return 0.0, 0.0, 0
        base_seen.add(r)
        n = baseline_nodes[r]
        fl, hbm, nk, _, _ = _self_m(r, n)
        for ch in n.children:
            cf, chb, cnk = _eval_base_dag(ch)
            fl += cf
            hbm += chb
            nk += cnk
        return fl, hbm, nk

    base_fl, base_hbm, base_nk = _eval_base_dag(root)
    base_wall_us = _eval_plan_cost(base_fl, base_hbm, base_nk)

    # DAG-aware fixed-point extraction:
    # best[cid] = (wall_us, tot_fl, tot_hbm, tot_nk, enode, stab, deps_frozenset)
    best: dict[int, tuple[float, float, float, int, ENode, dict[str, Any], frozenset[tuple[int, ENode]]]] = {}
    rejected_candidates: list[dict[str, Any]] = []
    seen_rejected: set[tuple[int, str]] = set()

    for _ in range(eg.num_classes() + 6):
        changed = False
        for cid in eg.all_roots():
            for n in eg.nodes(cid):
                ch_roots = [eg.find(c) for c in n.children]
                if any(cr == cid or cr not in best for cr in ch_roots):
                    continue
                # Cycle check over transitive dependencies
                if any(any(dc == cid for dc, _ in best[cr][6]) for cr in ch_roots):
                    continue
                fl, hbm, nk, alg_tag, stab = _self_m(cid, n)
                # Deduplicated DAG union of all materialized (e-class, enode) pairs!
                dep_union: set[tuple[int, ENode]] = {(cid, n)}
                for cr in ch_roots:
                    dep_union |= best[cr][6]
                # Deduplicate by canonical e-class id so shared subexpressions are counted strictly ONCE
                by_cid: dict[int, ENode] = {}
                for d_cid, d_n in dep_union:
                    by_cid[d_cid] = d_n
                tot_fl = 0.0
                tot_hbm = 0.0
                tot_nk = 0
                for d_cid, d_n in by_cid.items():
                    d_fl, d_hbm, d_nk, _, _ = _self_m(d_cid, d_n)
                    tot_fl += d_fl
                    tot_hbm += d_hbm
                    tot_nk += d_nk
                wall_us = _eval_plan_cost(tot_fl, tot_hbm, tot_nk)

                if not stab["stable"]:
                    rkey = (cid, n.op)
                    if rkey not in seen_rejected:
                        seen_rejected.add(rkey)
                        rejected_candidates.append(
                            {
                                "op": n.op,
                                "algorithm": alg_tag,
                                "reason": "REJECTED_NUMERICAL_INSTABILITY",
                                "wall_us_if_used": round(wall_us, 4),
                                "flops_if_used": tot_fl,
                                "stability": stab,
                            }
                        )
                    continue

                prev = best.get(cid)
                if (
                    prev is None
                    or wall_us < prev[0] - 1e-9
                    or (abs(wall_us - prev[0]) <= 1e-9 and tot_fl < prev[1] - 1e-6)
                ):
                    best[cid] = (wall_us, tot_fl, tot_hbm, tot_nk, n, stab, frozenset(by_cid.items()))
                    changed = True
        if not changed:
            break

    root_r = eg.find(root)
    if root_r not in best:
        # If every plan breaches the budget, report the unchanged baseline
        # with its failing operation rather than calling it a stable direct op.
        best.clear()
        base_stab: dict[str, Any] = max(
            (_self_m(cid, baseline_nodes[cid])[4] for cid in base_seen),
            key=lambda verdict: (not verdict["stable"], verdict["estimated_rel_error"]),
        )
        best[root_r] = (
            base_wall_us,
            base_fl,
            base_hbm,
            base_nk,
            baseline_nodes[root_r],
            base_stab,
            frozenset({(root_r, baseline_nodes[root_r])}),
        )

    opt_wall_us, _, _, _, opt_root_node, _, _ = best[root_r]
    seen_slow: set[tuple[str, float]] = set()
    for n in eg.nodes(root_r):
        ch_roots = [eg.find(c) for c in n.children]
        if n == opt_root_node or any(cr == root_r or cr not in best for cr in ch_roots):
            continue
        if any(any(dc == root_r for dc, _ in best[cr][6]) for cr in ch_roots):
            continue
        fl, hbm, nk, alg_tag, stab = _self_m(root_r, n)
        if stab["stable"]:
            by_cid = {root_r: n}
            for cr in ch_roots:
                for d_cid, d_n in best[cr][6]:
                    by_cid[d_cid] = d_n
            t_fl = sum(_self_m(dc, dn)[0] for dc, dn in by_cid.items())
            t_hbm = sum(_self_m(dc, dn)[1] for dc, dn in by_cid.items())
            t_nk = sum(_self_m(dc, dn)[2] for dc, dn in by_cid.items())
            t_w = _eval_plan_cost(t_fl, t_hbm, t_nk)
            skey = (n.op, round(t_w, 3))
            if t_w > opt_wall_us * policy["slower_ratio"] and skey not in seen_slow:
                seen_slow.add(skey)
                rejected_candidates.append(
                    {
                        "op": n.op,
                        "algorithm": alg_tag,
                        "reason": "REJECTED_HARDWARE_SLOWER",
                        "wall_us_if_used": round(t_w, 4),
                        "flops_if_used": t_fl,
                        "stability": stab,
                    }
                )
    return best, rejected_candidates, base_wall_us, base_fl, base_hbm, base_nk


def _eval_enode_concrete(
    eg: TensorEGraph,
    cid: int,
    node_map: Mapping[int, ENode],
    env: Mapping[str, Any],
    memo: dict[int, Any],
) -> Any:
    """Evaluate a pure-Python small-matrix witness on an extracted E-Graph DAG (zero NumPy)."""
    r = eg.find(cid)
    if r in memo:
        return memo[r]
    n = node_map[r]
    m = eg.meta(r)

    def _mm(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        ra, ka, cb = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][t] * B[t][j] for t in range(ka)) for j in range(cb)] for i in range(ra)]

    def _tr(A: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    if n.op in ("var", "param", "scalar"):
        val = env[m.label]
    elif n.op == "transpose":
        val = _tr(_eval_enode_concrete(eg, n.children[0], node_map, env, memo))
    elif n.op == "matmul":
        a = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        b = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
        a_2d = a if (isinstance(a, list) and a and isinstance(a[0], list)) else [a]
        b_2d = b if (isinstance(b, list) and b and isinstance(b[0], list)) else [[v] for v in b]
        val = _mm(a_2d, b_2d)
    elif n.op == "add":
        a = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        b = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
        if isinstance(a, list) and a and isinstance(a[0], list):
            val = [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]
        else:
            val = [a[i] + b[i] for i in range(len(a))]
    elif n.op == "bias_add":
        a = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        b = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
        brow = b[0] if (isinstance(b, list) and b and isinstance(b[0], list)) else b
        val = [[a[i][j] + brow[j] for j in range(len(a[0]))] for i in range(len(a))]
    elif n.op == "scale":
        s = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        a = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
        if isinstance(s, list):
            sf = float(s[0][0] if isinstance(s[0], list) else s[0])
        else:
            sf = float(s)
        if isinstance(a, list) and a and isinstance(a[0], list):
            val = [[v * sf for v in row] for row in a]
        else:
            val = [v * sf for v in a]
    elif n.op == "scale_rows":
        g = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        w = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
        gvec = g[0] if isinstance(g[0], list) else g
        val = [[w[i][j] * gvec[i] for j in range(len(w[0]))] for i in range(len(w))]
    elif n.op == "rmsnorm":
        x = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        unit = []
        for row in x:
            rstd = 1.0 / math.sqrt(sum(v * v for v in row) / len(row) + 1e-6)
            unit.append([v * rstd for v in row])
        if len(n.children) == 2:
            g = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
            gvec = g[0] if isinstance(g[0], list) else g
            val = [[row[j] * gvec[j] for j in range(len(row))] for row in unit]
        else:
            val = unit
    elif n.op == "layernorm":
        x = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        unit = []
        for row in x:
            mu = sum(row) / len(row)
            var = sum((v - mu) ** 2 for v in row) / len(row)
            rstd = 1.0 / math.sqrt(var + 1e-5)
            unit.append([(v - mu) * rstd for v in row])
        if len(n.children) == 3:
            g = _eval_enode_concrete(eg, n.children[1], node_map, env, memo)
            bt = _eval_enode_concrete(eg, n.children[2], node_map, env, memo)
            gvec = g[0] if isinstance(g[0], list) else g
            bvec = bt[0] if isinstance(bt[0], list) else bt
            val = [[row[j] * gvec[j] + bvec[j] for j in range(len(row))] for row in unit]
        else:
            val = unit
    elif n.op == "softmax":
        x = _eval_enode_concrete(eg, n.children[0], node_map, env, memo)
        val = []
        for row in x:
            mx = max(row)
            ex = [math.exp(v - mx) for v in row]
            s = sum(ex)
            val.append([v / s for v in ex])
    else:
        raise ValueError(f"Concrete witness unsupported for op {n.op!r}")
    memo[r] = val
    return val


def discover_egraph_from_expr(
    expr: str,
    tensors: Mapping[str, Mapping[str, Any]],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    eval_mode: bool | None = None,
    verify_numeric: bool | None = None,
    max_rel_error_budget: float | None = None,
) -> dict[str, Any]:
    """Parse an arbitrary user tensor expression into `TensorEGraph`, saturate, and extract DAG-optimal form.

    Supported expression syntax (parsed safely via `ast.parse`, never `eval()`):
      - Binary ops: `A @ B` (matmul), `A + B` (add), `s * A` (scalar scale)
      - Attributes: `A.T` (transpose)
      - Calls: `RMSNorm(X, g)`, `LayerNorm(X, g, b)`, `Softmax(X)`, `Scale(s, A)`

    `tensors` maps identifier -> `{"shape": [M, K], "const": bool}` (or `[1]` for scalars).
    """
    return _discover(expr, tensors, gpu, dtype, eval_mode, verify_numeric, max_rel_error_budget)


def _discover(
    expr: str,
    tensors: Mapping[str, Mapping[str, Any]],
    gpu: str | GPU | None,
    dtype: str | None,
    eval_mode: bool | None,
    verify_numeric: bool | None,
    max_rel_error_budget: float | None,
    preset: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    allow_strassen: bool = False,
) -> dict[str, Any]:
    policy: Mapping[str, Any] = ALGEBRA["egraph"]
    if max_rel_error_budget is None:
        max_rel_error_budget = settings("discover")["max_rel_err"]
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("expr must be a non-empty tensor expression string")
    if not isinstance(tensors, Mapping) or (not tensors and not attributes):
        raise ValueError("tensors must be a non-empty mapping of symbol -> {'shape': [...], 'const': bool}")
    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))
    eval_mode = api_flag("eval_mode", eval_mode)
    verify_numeric = api_flag("verify_numeric", verify_numeric)
    tol = _strict_float(max_rel_error_budget, "max_rel_error_budget", min_val=1e-15, exclusive_min=True)

    try:
        tree = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid tensor expression syntax: {exc}") from exc
    eg = TensorEGraph(max_nodes=policy["max_expression_nodes"] if preset is None else None)
    baseline_nodes: dict[int, ENode] = {}
    leaf_ids: dict[str, int] = {}

    def _add_b(node: ENode, meta: EClassMeta) -> int:
        eid = eg.add(node, meta)
        if eid < 0:
            raise ValueError("Expression exceeded TensorEGraph max_nodes budget")
        r = eg.find(eid)
        if r not in baseline_nodes:
            baseline_nodes[r] = eg._canonicalize_node(node)
        return r

    for sym, spec in tensors.items():
        if not isinstance(sym, str) or not sym.isidentifier():
            raise ValueError(f"Invalid tensor symbol {sym!r}")
        if not isinstance(spec, Mapping) or "shape" not in spec:
            raise ValueError(f"tensors[{sym!r}] must be a dict with 'shape'")
        raw_shp = spec["shape"]
        if not isinstance(raw_shp, (list, tuple)) or not raw_shp:
            raise ValueError(f"tensors[{sym!r}]['shape'] must be a non-empty list of ints")
        shp = tuple(_strict_int(d, f"tensors[{sym!r}].shape", min_val=1) for d in raw_shp)
        is_c = bool(spec.get("const", False))
        op_leaf = "scalar" if shp == (1,) else ("param" if is_c else "var")
        leaf_ids[sym] = _add_b(
            ENode(op_leaf, (), (("name", sym),)), EClassMeta(shp, is_const=is_c, label=spec.get("label", sym))
        )

    def _build(node: ast.AST) -> int:
        if isinstance(node, ast.Name):
            if node.id not in leaf_ids:
                raise ValueError(f"Unknown symbol {node.id!r} in expr; declare it in tensors")
            return leaf_ids[node.id]
        if isinstance(node, ast.Attribute) and node.attr == "T":
            inner = _build(node.value)
            sh = eg.meta(inner).shape
            if len(sh) < 2:
                raise ValueError(f"Transpose .T requires rank >= 2, got shape {sh}")
            tsh = sh[:-2] + (sh[-1], sh[-2])
            return _add_b(ENode("transpose", (inner,)), EClassMeta(tsh, is_const=eg.meta(inner).is_const))
        if isinstance(node, ast.BinOp):
            l_id = _build(node.left)
            r_id = _build(node.right)
            sl, sr = eg.meta(l_id).shape, eg.meta(r_id).shape
            is_c = eg.meta(l_id).is_const and eg.meta(r_id).is_const
            if isinstance(node.op, ast.MatMult):
                if len(sl) < 2 or len(sr) < 2 or sl[-1] != sr[-2]:
                    raise ValueError(f"Incompatible matmul shapes {sl} @ {sr}")
                bl, br = sl[:-2], sr[:-2]
                if bl and br and bl != br:
                    raise ValueError(f"Incompatible batched matmul prefix shapes {sl} @ {sr}")
                b_pref = bl if len(bl) >= len(br) else br
                osh = b_pref + (sl[-2], sr[-1])
                flags: tuple[tuple[str, bool], ...] = (("allow_strassen", True),) if allow_strassen else ()
                return _add_b(ENode("matmul", (l_id, r_id), flags), EClassMeta(osh, is_const=is_c))
            if isinstance(node.op, ast.Add):
                if sl != sr:
                    raise ValueError(f"Incompatible add shapes {sl} + {sr}")
                return _add_b(ENode("add", (l_id, r_id)), EClassMeta(sl, is_const=is_c))
            if isinstance(node.op, ast.Mult):
                if sl == (1,):
                    return _add_b(ENode("scale", (l_id, r_id)), EClassMeta(sr, is_const=is_c))
                if sr == (1,):
                    return _add_b(ENode("scale", (r_id, l_id)), EClassMeta(sl, is_const=is_c))
                raise ValueError(
                    f"Unsupported non-scalar '*' between shapes {sl} and {sr}; use scalar (1,) for Scale"
                )
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.keywords:
                raise ValueError("Tensor expression calls accept positional arguments only")
            fn = node.func.id
            args_ids = [_build(a) for a in node.args]
            if fn in COSTS and COSTS[fn].elementwise and len(args_ids) == 1:
                return _add_b(ENode(fn, tuple(args_ids)), EClassMeta(eg.meta(args_ids[0]).shape))
            if fn == "Kronecker" and len(args_ids) == 3:
                a, b, x = (eg.meta(idx).shape for idx in args_ids)
                if len(a) != 2 or len(b) != 2 or x != (b[1], a[1]):
                    raise ValueError(f"Kronecker(A, B, X) requires compatible matrices, got {a}, {b}, {x}")
                return _add_b(ENode("kronecker_dense", tuple(args_ids)), EClassMeta((a[0] * b[0], 1)))
            if fn == "RMSNorm" and len(args_ids) == 2:
                sx, sg = eg.meta(args_ids[0]).shape, eg.meta(args_ids[1]).shape
                if len(sx) < 2 or sg != (sx[-1],):
                    raise ValueError(
                        f"RMSNorm(X, g) expects rank>=2 X and g shape ({sx[-1] if sx else '?'},), got {sx}, {sg}"
                    )
                return _add_b(
                    ENode("rmsnorm", tuple(args_ids), (("has_gamma", True),)), EClassMeta(sx, is_const=False)
                )
            if fn == "LayerNorm" and len(args_ids) == 3:
                sx, sg, sb = (
                    eg.meta(args_ids[0]).shape,
                    eg.meta(args_ids[1]).shape,
                    eg.meta(args_ids[2]).shape,
                )
                if len(sx) < 2 or sg != (sx[-1],) or sb not in ((sx[-1],), (1, sx[-1])):
                    raise ValueError(
                        f"LayerNorm(X, g, b) expects rank>=2 X and (D,) affine weights, got {sx}, {sg}, {sb}"
                    )
                return _add_b(
                    ENode("layernorm", tuple(args_ids), (("has_affine", True),)),
                    EClassMeta(sx, is_const=False),
                )
            if fn == "Softmax" and len(args_ids) == 1:
                return _add_b(
                    ENode("softmax", (args_ids[0],)), EClassMeta(eg.meta(args_ids[0]).shape, is_const=False)
                )
            if fn == "Scale" and len(args_ids) == 2:
                if eg.meta(args_ids[0]).shape != (1,):
                    raise ValueError(
                        f"Scale(s, A) expects scalar s shape (1,), got {eg.meta(args_ids[0]).shape}"
                    )
                return _add_b(
                    ENode("scale", (args_ids[0], args_ids[1])),
                    EClassMeta(
                        eg.meta(args_ids[1]).shape,
                        is_const=(eg.meta(args_ids[0]).is_const and eg.meta(args_ids[1]).is_const),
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
            shape = (attributes["b"], attributes["cout"], attributes["h"], attributes["w"])
        else:
            shape = (attributes["rows"],)
        root = _add_b(ENode(expr, (), tuple(attributes.items())), EClassMeta(shape))
    else:
        root = _build(tree)
    base_expr = _format_egraph_expr(eg, root, baseline_nodes)
    rules_applied = _saturate_tensor_egraph(eg, max_iters=policy["max_iterations"])
    best, rejected_candidates, base_wall_us, base_fl, base_hbm, base_nk = _extract_dag_optimal(
        eg, root, baseline_nodes, dev, dk, b_elem, eval_mode, tol
    )
    root_r = eg.find(root)
    opt_wall_us, opt_fl, opt_hbm, opt_nk, _, opt_stab, _ = best[root_r]
    best_node_map = {eg.find(c): n for c, n in baseline_nodes.items()}
    best_node_map.update({c: v[4] for c, v in best.items()})
    opt_expr = _format_egraph_expr(eg, root_r, best_node_map)

    # Generic zero-NumPy randomized Schwartz-Zippel witness over scaled small shapes
    witness: dict[str, Any] = {"verified": None, "note": "skipped"}
    # Only the shipped identities have canned reference witnesses. Custom graphs
    # are checked by interpreting their actual extracted DAGs.
    if verify_numeric and preset and current_config().source_for("egraphs", preset).startswith("package:"):
        witness = _run_pure_python_schwartz_zippel(preset)
    elif verify_numeric and tensors:
        rng = random.Random(101)
        unique_dims = sorted({int(d) for spec in tensors.values() for d in spec["shape"] if int(d) > 1})
        dim_map = {d: (2 + (idx % 4)) for idx, d in enumerate(unique_dims)}
        dim_map[1] = 1
        env: dict[str, Any] = {}
        for sym, spec in tensors.items():
            sh = tuple(dim_map[int(d)] for d in spec["shape"])
            if len(sh) == 1:
                env[spec.get("label", sym)] = [rng.uniform(0.4, 1.2) for _ in range(sh[0])]
            elif len(sh) == 2:
                env[spec.get("label", sym)] = [
                    [rng.uniform(-0.6, 0.6) for _ in range(sh[1])] for _ in range(sh[0])
                ]
            else:
                env = {}
                break
        if env:
            try:
                base_map = {eg.find(c): n for c, n in baseline_nodes.items()}
                y_ref = _eval_enode_concrete(eg, root, base_map, env, {})
                y_opt = _eval_enode_concrete(eg, root_r, best_node_map, env, {})
                if isinstance(y_ref, list) and y_ref and isinstance(y_ref[0], list):
                    err = max(
                        abs(y_ref[i][j] - y_opt[i][j])
                        for i in range(len(y_ref))
                        for j in range(len(y_ref[0]))
                    )
                elif isinstance(y_ref, list):
                    err = max(abs(y_ref[i] - y_opt[i]) for i in range(len(y_ref)))
                else:
                    err = abs(float(y_ref) - float(y_opt))
                witness = {
                    "verified": bool(err < 1e-11),
                    "max_abs_diff_fp64": float(f"{err:.3e}"),
                    "witness": f"generic_dag_sz(dims={dim_map})",
                }
            except Exception as exc:
                witness = {"verified": None, "note": f"witness_skipped: {exc}"}

    return {
        "kind": "egraph_algebraic_discovery",
        "preset": preset or "custom_expr",
        **({"input_expression": expr.strip()} if preset is None else {}),
        "device": dev.name,
        "dtype": dk,
        "eval_mode": eval_mode,
        "dag_aware_extraction": True,
        "egraph_stats": {
            "eclasses": eg.num_classes(),
            "enodes": eg.num_nodes(),
            "rule_applications": rules_applied,
        },
        "baseline": {
            "expression": base_expr,
            "flops": base_fl,
            "hbm_bytes": base_hbm,
            "kernels": base_nk,
            "wall_us": round(base_wall_us, 4),
        },
        "discovered": {
            "expression": opt_expr,
            "flops": opt_fl,
            "hbm_bytes": opt_hbm,
            "kernels": opt_nk,
            "wall_us": round(opt_wall_us, 4),
            "stability": opt_stab,
        },
        "speedup_x": round(base_wall_us / max(opt_wall_us, 1e-9), 4),
        "flop_reduction_x": round(base_fl / max(opt_fl, 1.0), 4),
        "hbm_reduction_x": round(base_hbm / max(opt_hbm, 1.0), 4),
        "rewrite_improved": bool(
            opt_wall_us < base_wall_us - 1e-6 or opt_fl < base_fl - 1.0 or opt_hbm < base_hbm - 1.0
        ),
        "rejected_candidates": rejected_candidates,
        "numerical_equivalence_witness": witness,
    }


publish_records("proofline.alg_discover", ENode, EClassMeta, TensorEGraph)
