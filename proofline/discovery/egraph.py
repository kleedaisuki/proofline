"""Tensor e-graph and a single lowering path for custom and packaged expressions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline._compat import publish_records
from proofline._native import equality
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.launches import _launch_inputs
from proofline.config import current_config, settings
from proofline.discovery.policies import (
    ALGEBRA,
    AMPLIFICATION,
    COSTS,
    TEMPLATES,
    Template,
    api_flag,
)
from proofline.discovery.stability import (
    _budget,
    _norm_dtype,
    _resolve_gpu,
    _stability_report,
)
from proofline.discovery.tensor_expression import (
    EClassMeta,
    ENode,
    TensorExpression,
    parse_expression,
)
from proofline.discovery.witnesses import (
    _run_pure_python_schwartz_zippel,
    check_extraction,
)
from proofline.hardware.devices import GPU, dtype_bytes


class TensorEGraph:
    """Editable legacy e-graph and serialization contract; search owns a native graph."""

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


def _search_policy() -> equality.SearchPolicy:
    """Own formula tapes once per configuration, independent of hardware and workload."""
    policy: dict[str, Any] = dict(ALGEBRA["egraph"])
    policy["enabled_rules"] = set(policy["enabled_rules"])
    return equality.SearchPolicy(policy, dict(COSTS), dict(AMPLIFICATION))


def _rejections(result: equality.Discovery, budget: equality.ErrorBudget) -> list[dict[str, Any]]:
    rejected: list[dict[str, Any]] = []
    shown: set[tuple[str, float]] = set()
    for item in result.rejected:
        assessment: equality.Assessment = item.assessment
        if not item.unstable:
            display: tuple[str, float] = (item.op, round(assessment.wall_us, 3))
            if display in shown:
                continue
            shown.add(display)
        rejected.append(
            {
                "op": item.op,
                "algorithm": assessment.stability.algorithm,
                "reason": "REJECTED_NUMERICAL_INSTABILITY" if item.unstable else "REJECTED_HARDWARE_SLOWER",
                "wall_us_if_used": round(assessment.wall_us, 4),
                "flops_if_used": assessment.work,
                "stability": _stability_report(assessment.stability, budget),
            }
        )
    return rejected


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

    The native search saturates configured algebraic identities within the
    node and iteration budgets. Extraction prices a DAG of shared values and
    records alternatives rejected by the error budget or target cost.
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
    dev: GPU = _resolve_gpu(gpu)
    dk: str = _norm_dtype(dtype)
    b_elem: float = float(dtype_bytes(dk))
    eval_mode = api_flag("eval_mode", eval_mode)
    verify_numeric = api_flag("verify_numeric", verify_numeric)
    tol: float = _strict_float(
        max_rel_error_budget, "max_rel_error_budget", min_val=1e-15, exclusive_min=True
    )

    original: TensorExpression = parse_expression(expr, tensors, attributes, allow_strassen)
    max_nodes: int = policy["max_expression_nodes" if preset is None else "max_nodes"]
    search: equality.SearchPolicy = current_config().memoize(_search_policy)
    budget: equality.ErrorBudget = _budget(dk, tol)
    result: equality.Discovery = search.discover(
        original.nodes,
        original.metadata,
        original.root,
        budget,
        eval_mode,
        max_nodes,
        dev.peak_flops(dk),
        dev.BW,
        b_elem,
        *_launch_inputs(dev),
    )
    base: equality.Assessment = result.baseline
    opt: equality.Assessment = result.candidate
    selected: TensorExpression = TensorExpression.from_selection(result, tensors)
    witness: dict[str, Any] = {"verified": None, "note": "skipped"}
    if verify_numeric and preset and current_config().source_for("egraphs", preset).startswith("package:"):
        witness = _run_pure_python_schwartz_zippel(preset)
    elif verify_numeric and tensors:
        witness = check_extraction(original, selected, tensors)

    return {
        "kind": "egraph_algebraic_discovery",
        "preset": preset or "custom_expr",
        **({"input_expression": expr.strip()} if preset is None else {}),
        "device": dev.name,
        "dtype": dk,
        "eval_mode": eval_mode,
        "dag_aware_extraction": True,
        "egraph_stats": {
            "eclasses": result.classes,
            "enodes": result.nodes,
            "rule_applications": result.applications,
        },
        "baseline": {
            "expression": original.render(eval_mode),
            "flops": base.work,
            "hbm_bytes": base.traffic,
            "kernels": int(base.kernels),
            "wall_us": round(base.wall_us, 4),
        },
        "discovered": {
            "expression": selected.render(eval_mode),
            "flops": opt.work,
            "hbm_bytes": opt.traffic,
            "kernels": int(opt.kernels),
            "wall_us": round(opt.wall_us, 4),
            "stability": _stability_report(opt.stability, budget),
        },
        "speedup_x": round(base.wall_us / max(opt.wall_us, 1e-9), 4),
        "flop_reduction_x": round(base.work / max(opt.work, 1.0), 4),
        "hbm_reduction_x": round(base.traffic / max(opt.traffic, 1.0), 4),
        "rewrite_improved": bool(
            opt.wall_us < base.wall_us - 1e-6
            or opt.work < base.work - 1.0
            or opt.traffic < base.traffic - 1.0
        ),
        "rejected_candidates": _rejections(result, budget),
        "numerical_equivalence_witness": witness,
    }


publish_records("proofline.alg_discover", ENode, EClassMeta, TensorEGraph)
