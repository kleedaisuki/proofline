"""Estimate traffic, thread-block grids and exact service time for a staged DAG."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import prod
from typing import Any, NamedTuple, TypedDict

from proofline._native import stage_demands
from proofline._native.stage_demands import WeightOrigin
from proofline.compiler.plans.operators import (
    _CHANNEL_FIRST_NORM_TOKENS,
    _has_affine_norm_weights,
    _is_shape_preserving_reduction,
    _name_tokens,
    _norm_family_matches,
    _op_family,
    _parse_valid_normalized_shape,
    _resolve_instancenorm_channel_axis,
    _resolve_reduction_spec,
    _valid_gemm_dim,
)
from proofline.compiler.plans.policy import Tiles, current_policy
from proofline.compiler.plans.quantities import (
    _fr_to_float,
    _prod_shape_strict,
    _req_exact_nonneg,
)
from proofline.graph.autodiff_bounds import OpNode


class _Machine(NamedTuple):
    processors: Fraction
    activation_bytes: Fraction
    weight_bytes: Fraction
    flops_per_second: Fraction = Fraction(10**6)
    bytes_per_second: Fraction = Fraction(10**6)


class _Grid(NamedTuple):
    family: str
    rows: int | None = None
    columns: int | None = None
    batch: int | None = None
    elements: int | None = None
    query_length: int | None = None
    query_count: int | None = None
    reduction_blocks: int | None = None


class _Storage(NamedTuple):
    elements: int | None
    output_bytes: Fraction
    saved_bytes: Fraction | None = None
    origin: WeightOrigin = WeightOrigin.NONE
    amount: Fraction = Fraction(0)
    inner: int = 0
    columns: int = 0
    batch: int = 1
    bias: bool = False


class _Work(NamedTuple):
    grid: _Grid
    storage: _Storage
    work: Fraction
    traffic: Fraction
    tiled: Fraction


def _grid(node: OpNode, fam: str) -> _Grid:
    attrs: dict[str, Any] = node.attrs if isinstance(node.attrs, dict) else {}
    shape: Any = attrs.get("out_shape")
    _, elements = _prod_shape_strict(shape)
    m, n, b = attrs.get("M"), attrs.get("N"), attrs.get("batch")
    if fam == "gemm":
        return _Grid(
            fam,
            m if _valid_gemm_dim(m, allow_zero=True) else None,
            n if _valid_gemm_dim(n, allow_zero=True) else None,
            1 if b is None else b if _valid_gemm_dim(b, allow_zero=True) else None,
            elements,
        )
    grid: _Grid = _Grid(fam, elements=elements)
    if elements:
        if fam == "sdpa" and len(shape) >= 2:
            return grid._replace(query_length=shape[-2], query_count=prod(shape[:-2]))
        if fam == "reduction":
            spec: dict[str, Any] = _resolve_reduction_spec(node, shape)
            if spec["valid"]:
                return grid._replace(reduction_blocks=spec["n_ctas"])
    return grid


def _estimate_stage_ctas(
    node: OpNode, fam: str, b_act: Fraction | float, tiles: Tiles | None = None
) -> int:
    machine: _Machine = _Machine(Fraction(1), Fraction(b_act), Fraction(1))
    return stage_demands.blocks(
        tiles or current_policy().tiles,
        machine,
        _grid(node, fam),
        _req_exact_nonneg(node.W_fwd, "node.W_fwd"),
        _req_exact_nonneg(node.Q_fwd, "node.Q_fwd"),
        _req_exact_nonneg(node.Q_hk_fwd, "node.Q_hk_fwd"),
    )


# Source dtype aliases are frontend metadata. Explicit output types take
# precedence over inferred representations for indices and predicates.
_OUTPUT_BYTES: dict[str, Fraction] = {
    alias: Fraction(width)
    for width, names in (
        (
            1,
            "bool bool_ int8 uint8 uint i8 u8 fp8 float8 float8_e4m3fn float8_e5m2 float8_e4m3fnuz float8_e5m2fnuz f8e4m3fn f8e5m2 f8e4m3fnuz f8e5m2fnuz",
        ),
        (2, "int16 uint16 i16 u16 fp16 float16 bf16 bfloat16 half"),
        (4, "int int32 uint32 i32 u32 fp32 float32 float"),
        (8, "int64 uint64 i64 u64 long fp64 float64 double complex64"),
        (16, "complex128"),
    )
    for alias in names.split()
}
_PREDICATES: frozenset[str] = frozenset(
    "eq ne lt le gt ge isnan isinf isfinite logical_and logical_or logical_xor logical_not all any".split()
)
_INDICES: frozenset[str] = frozenset(
    "argmax argmin argsort nonzero searchsorted bincount multinomial".split()
)


def _output_width(attrs: dict[str, Any], tokens: set[str], default: Fraction) -> Fraction:
    raw: Any = attrs.get("out_dtype") or attrs.get("output_dtype") or attrs.get("dtype")
    if isinstance(raw, str):
        width: Fraction | None = _OUTPUT_BYTES.get(raw.strip().lower().replace("torch.", ""))
        if width is not None:
            return width
    if tokens & _PREDICATES:
        return Fraction(1)
    if tokens & _INDICES:
        return Fraction(8)
    return default + 8 if "topk" in tokens else default


def _storage(node: OpNode, fam: str, b_act_fr: Fraction, elements: int | None) -> _Storage:
    attrs: dict[str, Any] = node.attrs if isinstance(node.attrs, dict) else {}
    nm_low = str(node.name or "").strip().lower()
    nm_toks = _name_tokens(nm_low)
    kind_toks_all = _name_tokens(str(node.kind or "").strip().lower())
    op_all_toks = nm_toks | kind_toks_all

    saved: Fraction | None = None
    if elements is None and node.act_save_bytes is not None:
        saved = _req_exact_nonneg(node.act_save_bytes, "node.act_save_bytes")
    fact: _Storage = _Storage(elements, _output_width(attrs, op_all_toks, b_act_fr), saved)
    if fam == "gemm" or "embedding" in op_all_toks:
        key: str = (
            "static_weight_bytes" if attrs.get("static_weight_bytes") is not None else "param_bytes"
        )
        explicit: Fraction | None = (
            _req_exact_nonneg(attrs[key], f"attrs.{key}") if attrs.get(key) is not None else None
        )
        embedding: bool = "embedding" in op_all_toks
        if not embedding and (
            attrs.get("has_static_weight") is False
            or (
                len(node.parents or ()) >= 2
                and attrs.get("has_static_weight") is not True
                and explicit is None
            )
        ):
            return fact
        if explicit is not None:
            return fact._replace(origin=WeightOrigin.EXPLICIT, amount=explicit)
        if embedding:
            return fact._replace(origin=WeightOrigin.EMBEDDING)
        inner, cols = attrs.get("K"), attrs.get("N")
        batch: Any = attrs.get("batch") if op_all_toks & {"bmm", "baddbmm"} else None
        if batch is None:
            batch = 1
        if _valid_gemm_dim(inner) and _valid_gemm_dim(cols) and _valid_gemm_dim(batch):
            return fact._replace(
                origin=WeightOrigin.PROJECTION, inner=inner, columns=cols, batch=batch
            )
        return fact._replace(origin=WeightOrigin.DENSE_RESIDUAL)
    if fam == "conv":
        if attrs.get("param_bytes") is not None:
            return fact._replace(
                origin=WeightOrigin.EXPLICIT,
                amount=_req_exact_nonneg(attrs["param_bytes"], "attrs.param_bytes"),
            )
        return fact._replace(origin=WeightOrigin.DENSE_RESIDUAL)
    if fam == "reduction" and _has_affine_norm_weights(node):
        all_toks_w = op_all_toks
        norm_fam_w = _norm_family_matches(
            all_toks_w, f"{nm_low} {str(node.kind or '').strip().lower()}"
        )
        affine_dim: int | None = None
        if norm_fam_w not in ("groupnorm", "instancenorm", "batchnorm") and not (
            all_toks_w & {"softmax", "logsoftmax"}
        ):
            _, affine_dim = _parse_valid_normalized_shape(attrs, attrs.get("out_shape"))
        if affine_dim is None:
            sh = attrs.get("out_shape")
            if isinstance(sh, (list, tuple)) and len(sh) >= 1:
                if norm_fam_w == "instancenorm":
                    ch_ax_w = _resolve_instancenorm_channel_axis(all_toks_w, len(sh), attrs)
                    cand_dim = sh[ch_ax_w]
                elif norm_fam_w in ("batchnorm", "groupnorm"):
                    cand_dim = sh[1] if len(sh) >= 2 else sh[-1]
                elif (
                    ("dim" in attrs) or ("axis" in attrs) or norm_fam_w in ("layernorm", "rmsnorm")
                ):
                    red_spec_w = _resolve_reduction_spec(node, sh)
                    axes_w = red_spec_w.get("axes")
                    if (
                        isinstance(axes_w, tuple)
                        and axes_w
                        and all(_valid_gemm_dim(sh[ax_w], allow_zero=False) for ax_w in axes_w)
                    ):
                        cand_dim = 1
                        for ax_w in axes_w:
                            cand_dim *= int(sh[ax_w])
                    else:
                        cand_dim = None
                else:
                    is_ch_first = bool(all_toks_w & _CHANNEL_FIRST_NORM_TOKENS) and len(sh) >= 2
                    cand_dim = sh[1] if is_ch_first else sh[-1]
                if cand_dim is not None and _valid_gemm_dim(cand_dim, allow_zero=False):
                    affine_dim = int(cand_dim)
        if affine_dim is not None and affine_dim > 0:
            is_rms = (norm_fam_w == "rmsnorm") or bool(all_toks_w & {"rmsnorm", "rms"})
            has_bias = attrs.get("bias") is not False
            return fact._replace(
                origin=WeightOrigin.AFFINE_NORM,
                amount=Fraction(affine_dim),
                bias=has_bias and not is_rms,
            )
    return fact


def _estimate_stage_act_and_weight_bytes_exact(
    node: OpNode, fam: str, b_act_fr: Fraction, b_wt_fr: Fraction
) -> tuple[Fraction, Fraction]:
    attrs: dict[str, Any] = node.attrs if isinstance(node.attrs, dict) else {}
    _, elements = _prod_shape_strict(attrs.get("out_shape"))
    machine: _Machine = _Machine(Fraction(1), b_act_fr, b_wt_fr)
    return stage_demands.transfers(
        current_policy().tiles,
        machine,
        _storage(node, fam, b_act_fr, elements),
        _req_exact_nonneg(node.Q_fwd, "node.Q_fwd"),
    )


def _estimate_stage_act_and_weight_bytes(
    node: OpNode, fam: str, b_act: float, b_wt: float
) -> tuple[float, float]:
    a_fr, w_fr = _estimate_stage_act_and_weight_bytes_exact(
        node, fam, Fraction(b_act), Fraction(b_wt)
    )
    return _fr_to_float(a_fr, "act_out_bytes"), _fr_to_float(w_fr, "wt_load_bytes")


class StageRecord(TypedDict):
    """Exact stage demands for ranking and their bounded display projections."""

    stage_id: int
    node_id: int
    name: str
    name_tokens: set[str]
    kind: str
    raw_kind: str
    family: str
    out_shape: tuple[int, ...] | None
    tile_independent: bool
    elementwise_elements: int
    is_shape_preserving_reduction: bool
    reduction_signature: tuple[Any, ...] | None
    reduction_contiguous_slice: bool
    reduction_slice_elems: int | None
    n_ctas: int
    q_fwd_fr: Fraction
    q_hk_fwd_fr: Fraction
    t_comp_us_fr: Fraction
    t_hk_us_fr: Fraction
    t_mem_us_fr: Fraction
    t_active_us_fr: Fraction
    t_tail_us_fr: Fraction
    act_out_bytes_fr: Fraction
    cons_act_read_cap_bytes_fr: Fraction
    t_comp_us: float
    t_hk_us: float
    t_active_us: float
    t_tail_us: float
    t_store_act_us: float
    t_load_wt_us: float
    t_read_act_us: float
    t_load_wt_us_fr: Fraction
    has_parent: bool
    parent_ids: list[int]


@dataclass(frozen=True)
class Stages:
    stage_records: list[StageRecord]
    distinct_families: list[str]
    stage_idx_by_node_id: dict[int, int]
    n_boundaries: int
    n_dep_boundaries: int


def build_stages(
    topo_nodes: list[OpNode],
    sm_count: int,
    w_nodes_fr: list[Fraction],
    q_nodes_fr: list[Fraction],
    q_hk_nodes_fr: list[Fraction],
    b_act_fr: Fraction,
    b_wt_fr: Fraction,
    f_eff_fr: Fraction,
    bw_fr: Fraction,
) -> Stages:
    n_stages: int = len(topo_nodes)
    # Extract per-stage physics cleanly from the verified topologically ordered DAG (exact Fraction bytes + times)
    stage_records: list[StageRecord] = []
    distinct_families: list[str] = []
    seen_fams: set[str] = set()
    stage_idx_by_node_id: dict[int, int] = {}

    tiles: Tiles = current_policy().tiles
    machine: _Machine = _Machine(Fraction(sm_count), b_act_fr, b_wt_fr, f_eff_fr, bw_fr)
    batch: list[_Work] = []
    for idx, node in enumerate(topo_nodes):
        family: str = _op_family(node)
        grid: _Grid = _grid(node, family)
        batch.append(
            _Work(
                grid,
                _storage(node, family, b_act_fr, grid.elements),
                w_nodes_fr[idx],
                q_nodes_fr[idx],
                q_hk_nodes_fr[idx],
            )
        )

    for idx, (node, work, priced) in enumerate(
        zip(topo_nodes, batch, stage_demands.prepare(tiles, machine, batch), strict=True)
    ):
        fam: str = work.grid.family
        if fam not in seen_fams:
            seen_fams.add(fam)
            distinct_families.append(fam)
        q_f_fr, q_hk_fr = work.traffic, work.tiled
        (
            n_ctas,
            t_comp_us_fr,
            t_hk_us_fr,
            t_mem_us_fr,
            t_active_us_fr,
            t_tail_us_fr,
            act_out_b_fr,
            cons_act_read_cap_b_fr,
            t_store_act_us_fr,
            t_load_wt_us_fr,
            t_read_act_us_fr,
        ) = priced
        t_comp_us: float = _fr_to_float(t_comp_us_fr, "t_comp_us")
        t_hk_us: float = _fr_to_float(t_hk_us_fr, "t_hk_us")
        t_active_us: float = _fr_to_float(t_active_us_fr, "t_active_us")
        t_tail_us: float = _fr_to_float(t_tail_us_fr, "t_tail_us")

        parent_ids = list(dict.fromkeys(() if node.parents is None else node.parents))
        has_parent = bool(len(parent_ids) > 0)
        stage_idx_by_node_id[int(node.id)] = idx
        n_attrs = node.attrs if isinstance(node.attrs, dict) else {}
        sh_el_i: int | None = work.grid.elements
        parsed_out_shape: tuple[int, ...] | None = (
            tuple(int(d) for d in n_attrs["out_shape"])
            if sh_el_i is not None
            and sh_el_i > 0
            and isinstance(n_attrs.get("out_shape"), (list, tuple))
            else None
        )
        is_sp_red = bool(fam == "reduction" and _is_shape_preserving_reduction(node))
        rspec_i = (
            _resolve_reduction_spec(node, parsed_out_shape)
            if (is_sp_red and parsed_out_shape is not None)
            else {"axes": None, "signature": None, "contiguous_slice": False, "slice_elems": None}
        )

        stage_records.append(
            {
                "stage_id": idx,
                "node_id": int(node.id),
                "name": str(node.name or f"stage_{idx}"),
                "name_tokens": _name_tokens(str(node.name or "").strip().lower()),
                "kind": str(node.kind or fam),
                "raw_kind": str(node.kind or ""),
                "family": fam,
                "out_shape": parsed_out_shape,
                "elementwise_elements": tiles.elementwise_elements,
                "tile_independent": bool(n_attrs.get("tile_independent") is True),
                "is_shape_preserving_reduction": is_sp_red,
                "reduction_signature": rspec_i["signature"],
                "reduction_contiguous_slice": bool(rspec_i["contiguous_slice"]),
                "reduction_slice_elems": rspec_i["slice_elems"],
                "n_ctas": int(n_ctas),
                "q_fwd_fr": q_f_fr,
                "q_hk_fwd_fr": q_hk_fr,
                "t_comp_us_fr": t_comp_us_fr,
                "t_hk_us_fr": t_hk_us_fr,
                "t_mem_us_fr": t_mem_us_fr,
                "t_active_us_fr": t_active_us_fr,
                "t_tail_us_fr": t_tail_us_fr,
                "act_out_bytes_fr": act_out_b_fr,
                "cons_act_read_cap_bytes_fr": cons_act_read_cap_b_fr,
                "t_comp_us": t_comp_us,
                "t_hk_us": t_hk_us,
                "t_active_us": t_active_us,
                "t_tail_us": t_tail_us,
                "t_store_act_us": _fr_to_float(t_store_act_us_fr, "t_store_act_us"),
                "t_load_wt_us": _fr_to_float(t_load_wt_us_fr, "t_load_wt_us"),
                "t_read_act_us": _fr_to_float(t_read_act_us_fr, "t_read_act_us"),
                "t_load_wt_us_fr": t_load_wt_us_fr,
                "has_parent": has_parent,
                "parent_ids": parent_ids,
            }
        )

    n_boundaries = n_stages - 1
    n_dep_boundaries = sum(1 for st in stage_records[1:] if st["has_parent"])

    return Stages(
        stage_records=stage_records,
        distinct_families=distinct_families,
        stage_idx_by_node_id=stage_idx_by_node_id,
        n_boundaries=n_boundaries,
        n_dep_boundaries=n_dep_boundaries,
    )
