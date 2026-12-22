"""Estimate traffic, thread-block grids and exact service time for a staged DAG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, TypedDict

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
    _ceil_div,
    _fr_to_float,
    _prod_shape_strict,
    _req_exact_nonneg,
)
from proofline.graph.autodiff_bounds import OpNode


def _estimate_stage_ctas(node: OpNode, fam: str, b_act: Fraction | float, tiles: Tiles | None = None) -> int:
    """Conservative integer CTA grid size estimate for a single stage using exact integer ceil-div."""
    if tiles is None:
        tiles = current_policy().tiles
    attrs = node.attrs if isinstance(node.attrs, dict) else {}
    if fam == "gemm":
        m = attrs.get("M")
        n = attrs.get("N")
        batch = attrs.get("batch", 1)
        if _valid_gemm_dim(m, allow_zero=True) and _valid_gemm_dim(n, allow_zero=True):
            if _valid_gemm_dim(batch, allow_zero=True):
                b = int(batch)
            else:
                b = 1 if batch is None else -1
            if b >= 0:
                if m == 0 or n == 0 or b == 0:
                    return 0
                bm = tiles.gemm_small_rows if m <= tiles.gemm_small_rows else tiles.gemm_large_rows
                bn = tiles.gemm_columns
                c_tot = b * _ceil_div(m, bm) * _ceil_div(n, bn)
                if c_tot <= 10**18:
                    return max(1, c_tot)
    sh_status, out_elems = _prod_shape_strict(attrs.get("out_shape"))
    if sh_status == "valid" and out_elems is not None:
        if out_elems == 0:
            return 0
        sh = attrs.get("out_shape")
        # Allow 2D unbatched SDPA `[L_q, d]` as well as 3D/4D `[B, H, L_q, d]`
        if fam == "sdpa" and isinstance(sh, (list, tuple)) and len(sh) >= 2:
            bh = 1
            for d in sh[:-2]:
                bh *= max(1, int(d))
            q_len = max(1, int(sh[-2]))
            return max(1, bh * _ceil_div(q_len, tiles.attention_rows))
        if fam == "reduction":
            rspec = _resolve_reduction_spec(node, sh)
            if rspec["valid"] and rspec["n_ctas"] is not None:
                return int(rspec["n_ctas"])
            return max(1, _ceil_div(out_elems, tiles.reduction_elements))
        if fam == "conv":
            return max(1, _ceil_div(out_elems, tiles.convolution_elements))
        return max(1, _ceil_div(out_elems, tiles.elementwise_elements))
    # Fallback when shape metadata is missing/invalid: exact rational ceil from max(Q_fwd, Q_hk_fwd)
    q_f_fr = _req_exact_nonneg(node.Q_fwd, "node.Q_fwd")
    q_hk_fr = _req_exact_nonneg(node.Q_hk_fwd, "node.Q_hk_fwd")
    q_eff_fr = max(q_f_fr, q_hk_fr)
    w_f_fr = _req_exact_nonneg(node.W_fwd, "node.W_fwd")
    if q_eff_fr <= 0 and w_f_fr <= 0:
        return 0
    b_exact = max(Fraction(b_act), Fraction(1, 2))
    ratio = q_eff_fr / b_exact
    est_elems = max(1, -(-ratio.numerator // ratio.denominator))
    if fam in ("gemm", "conv"):
        return max(1, _ceil_div(est_elems, tiles.unknown_dense_elements))
    return max(1, _ceil_div(est_elems, tiles.unknown_other_elements))


def _estimate_stage_act_and_weight_bytes_exact(
    node: OpNode, fam: str, b_act_fr: Fraction, b_wt_fr: Fraction
) -> tuple[Fraction, Fraction]:
    """Exact `Fraction` `(act_out_bytes, static_weight_load_bytes)` strictly bounded by `[0, Q_fwd]`."""
    q_fwd_fr = _req_exact_nonneg(node.Q_fwd, "node.Q_fwd")
    attrs = node.attrs if isinstance(node.attrs, dict) else {}

    def _check_finite_int(iv: int, lbl: str) -> Fraction:
        try:
            fv = float(iv)
        except OverflowError as exc:
            raise ValueError(f"{lbl} overflows float64: {iv!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{lbl} is non-finite in float64: {iv!r}")
        return Fraction(iv)

    nm_low = str(node.name or "").strip().lower()
    nm_toks = _name_tokens(nm_low)
    kind_toks_all = _name_tokens(str(node.kind or "").strip().lower())
    op_all_toks = nm_toks | kind_toks_all

    def _resolve_out_elem_bytes() -> Fraction:
        raw_dt = attrs.get("out_dtype") or attrs.get("output_dtype") or attrs.get("dtype")
        if isinstance(raw_dt, str) and raw_dt.strip():
            dt_k = raw_dt.strip().lower().replace("torch.", "")
            if dt_k in (
                "bool",
                "bool_",
                "int8",
                "uint8",
                "uint",
                "i8",
                "u8",
                "fp8",
                "float8",
                "float8_e4m3fn",
                "float8_e5m2",
                "float8_e4m3fnuz",
                "float8_e5m2fnuz",
                "f8e4m3fn",
                "f8e5m2",
                "f8e4m3fnuz",
                "f8e5m2fnuz",
            ):
                return Fraction(1)
            if dt_k in ("int16", "uint16", "i16", "u16", "fp16", "float16", "bf16", "bfloat16", "half"):
                return Fraction(2)
            if dt_k in ("int", "int32", "uint32", "i32", "u32", "fp32", "float32", "float"):
                return Fraction(4)
            if dt_k in ("int64", "uint64", "i64", "u64", "long", "fp64", "float64", "double", "complex64"):
                return Fraction(8)
            if dt_k in ("complex128",):
                return Fraction(16)
        if op_all_toks & {
            "eq",
            "ne",
            "lt",
            "le",
            "gt",
            "ge",
            "isnan",
            "isinf",
            "isfinite",
            "logical_and",
            "logical_or",
            "logical_xor",
            "logical_not",
            "all",
            "any",
        }:
            return Fraction(1)
        if op_all_toks & {"argmax", "argmin", "argsort", "nonzero", "searchsorted", "bincount", "multinomial"}:
            return Fraction(8)
        if "topk" in op_all_toks:
            return b_act_fr + Fraction(8)
        return b_act_fr

    out_b_fr = _resolve_out_elem_bytes()
    sh_status, out_elems = _prod_shape_strict(attrs.get("out_shape"))
    if sh_status == "valid" and out_elems is not None:
        act_out = min(q_fwd_fr, _check_finite_int(out_elems, "out_shape") * out_b_fr)
    else:
        if node.act_save_bytes is None:
            act_save_fr = None
        else:
            act_save_fr = _req_exact_nonneg(node.act_save_bytes, "node.act_save_bytes")
        if act_save_fr is not None and act_save_fr > 0:
            act_out = min(q_fwd_fr, act_save_fr)
        else:
            act_out = min(q_fwd_fr, q_fwd_fr * Fraction(1, 4))

    wt_bytes = Fraction(0)
    raw_parent_list = () if node.parents is None else tuple(node.parents)
    is_embedding_op = (str(node.kind or "").strip().lower() == "embedding") or ("embedding" in op_all_toks)
    if is_embedding_op:
        raw_esw_e = attrs.get("static_weight_bytes")
        emb_wt = _req_exact_nonneg(raw_esw_e, "attrs.static_weight_bytes") if raw_esw_e is not None else None
        if emb_wt is None:
            raw_pb_e = attrs.get("param_bytes")
            emb_wt = _req_exact_nonneg(raw_pb_e, "attrs.param_bytes") if raw_pb_e is not None else None
        if emb_wt is not None:
            wt_bytes = min(q_fwd_fr, emb_wt)
        else:
            wt_bytes = min(max(Fraction(0), q_fwd_fr - act_out), act_out)
    elif fam == "gemm":
        raw_esw = attrs.get("static_weight_bytes")
        explicit_static_wt = _req_exact_nonneg(raw_esw, "attrs.static_weight_bytes") if raw_esw is not None else None
        if explicit_static_wt is None:
            raw_pb = attrs.get("param_bytes")
            explicit_static_wt = _req_exact_nonneg(raw_pb, "attrs.param_bytes") if raw_pb is not None else None
        has_two_dynamic_parents = len(raw_parent_list) >= 2
        if attrs.get("has_static_weight") is False or (
            has_two_dynamic_parents and attrs.get("has_static_weight") is not True and explicit_static_wt is None
        ):
            wt_bytes = Fraction(0)
        elif explicit_static_wt is not None:
            wt_bytes = min(q_fwd_fr, explicit_static_wt)
        else:
            k_dim = attrs.get("K")
            n_dim = attrs.get("N")
            batch = attrs.get("batch", 1)
            kind_toks = _name_tokens(str(node.kind or "").strip().lower())
            is_bmm = bool((nm_toks | kind_toks) & {"bmm", "baddbmm"})
            batch_ok = (not is_bmm) or (batch is None) or _valid_gemm_dim(batch, allow_zero=False)
            if _valid_gemm_dim(k_dim, allow_zero=False) and _valid_gemm_dim(n_dim, allow_zero=False) and batch_ok:
                b_mult = int(batch) if (is_bmm and _valid_gemm_dim(batch, allow_zero=False) and int(batch) > 1) else 1
                prod_kn_fr = (
                    _check_finite_int(b_mult, "gemm.batch")
                    * _check_finite_int(k_dim, "gemm.K")
                    * _check_finite_int(n_dim, "gemm.N")
                    * b_wt_fr
                )
                try:
                    _ = float(prod_kn_fr)
                    wt_bytes = min(q_fwd_fr, prod_kn_fr)
                except OverflowError:
                    wt_bytes = q_fwd_fr
            else:
                wt_bytes = max(Fraction(0), q_fwd_fr - Fraction(2) * act_out)
    elif fam == "conv":
        raw_pb = attrs.get("param_bytes")
        p_b_fr = _req_exact_nonneg(raw_pb, "attrs.param_bytes") if raw_pb is not None else None
        if p_b_fr is not None:
            wt_bytes = min(q_fwd_fr, p_b_fr)
        else:
            wt_bytes = max(Fraction(0), q_fwd_fr - Fraction(2) * act_out)
    elif fam == "reduction" and _has_affine_norm_weights(node):
        kind_toks_w = _name_tokens(str(node.kind or "").strip().lower())
        all_toks_w = nm_toks | kind_toks_w
        norm_fam_w = _norm_family_matches(all_toks_w, f"{nm_low} {str(node.kind or '').strip().lower()}")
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
                elif ("dim" in attrs) or ("axis" in attrs) or norm_fam_w in ("layernorm", "rmsnorm"):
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
            n_vec = Fraction(1) if (is_rms or not has_bias) else Fraction(2)
            norm_w_b_fr = n_vec * _check_finite_int(affine_dim, "normalized_shape") * b_act_fr
            try:
                _ = float(norm_w_b_fr)
                wt_bytes = min(q_fwd_fr, norm_w_b_fr)
            except OverflowError:
                wt_bytes = q_fwd_fr

    if act_out + wt_bytes > q_fwd_fr and q_fwd_fr > 0:
        tot_w_a = act_out + wt_bytes
        act_out = (act_out * q_fwd_fr) / tot_w_a
        wt_bytes = (wt_bytes * q_fwd_fr) / tot_w_a
    return max(Fraction(0), act_out), max(Fraction(0), wt_bytes)


def _estimate_stage_act_and_weight_bytes(node: OpNode, fam: str, b_act: float, b_wt: float) -> tuple[float, float]:
    a_fr, w_fr = _estimate_stage_act_and_weight_bytes_exact(node, fam, Fraction(b_act), Fraction(b_wt))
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
    us_per_byte: Fraction = Fraction(10**6) / bw_fr
    us_per_flop: Fraction = Fraction(10**6) / f_eff_fr
    for idx, node in enumerate(topo_nodes):
        w_f_fr = w_nodes_fr[idx]
        q_f_fr = q_nodes_fr[idx]
        q_hk_fr = q_hk_nodes_fr[idx]

        fam = _op_family(node)
        if fam not in seen_fams:
            seen_fams.add(fam)
            distinct_families.append(fam)

        t_comp_us_fr: Fraction = w_f_fr * us_per_flop
        t_hk_us_fr: Fraction = q_hk_fr * us_per_byte
        t_mem_us_fr: Fraction = max(q_f_fr, q_hk_fr) * us_per_byte
        t_active_us_fr = max(t_comp_us_fr, t_mem_us_fr)
        t_comp_us = _fr_to_float(t_comp_us_fr, "t_comp_us")
        t_hk_us = _fr_to_float(t_hk_us_fr, "t_hk_us")
        t_active_us = _fr_to_float(t_active_us_fr, "t_active_us")

        n_ctas = _estimate_stage_ctas(node, fam, b_act_fr, tiles)
        if n_ctas <= 0:
            tail_ratio_fr = Fraction(0)
        else:
            waves = _ceil_div(n_ctas, sm_count)
            total_slots = waves * sm_count
            if n_ctas >= sm_count:
                tail_ratio_fr = Fraction(total_slots - n_ctas, n_ctas)
            else:
                tail_ratio_fr = Fraction(sm_count - n_ctas, 2 * sm_count)
        t_tail_us_fr = max(Fraction(0), t_active_us_fr * tail_ratio_fr)
        t_tail_us = _fr_to_float(t_tail_us_fr, "t_tail_us")

        act_out_b_fr, wt_load_b_fr = _estimate_stage_act_and_weight_bytes_exact(node, fam, b_act_fr, b_wt_fr)
        cons_act_read_cap_b_fr = max(Fraction(0), q_f_fr - wt_load_b_fr - act_out_b_fr)
        t_store_act_us_fr: Fraction = act_out_b_fr * us_per_byte
        t_load_wt_us_fr: Fraction = wt_load_b_fr * us_per_byte
        t_read_act_us_fr: Fraction = cons_act_read_cap_b_fr * us_per_byte

        parent_ids = list(dict.fromkeys(() if node.parents is None else node.parents))
        has_parent = bool(len(parent_ids) > 0)
        stage_idx_by_node_id[int(node.id)] = idx
        n_attrs = node.attrs if isinstance(node.attrs, dict) else {}
        sh_st_i, sh_el_i = _prod_shape_strict(n_attrs.get("out_shape"))
        parsed_out_shape: tuple[int, ...] | None = (
            tuple(int(d) for d in n_attrs["out_shape"])
            if sh_st_i == "valid"
            and sh_el_i is not None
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
