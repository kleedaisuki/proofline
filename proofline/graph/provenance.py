"""View identity, causal masks and contiguous groups of repeated attention heads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from . import aten as torch_meter
from .metadata import Packet, TensorInfo

if TYPE_CHECKING:
    from proofline.graph.autodiff_bounds import _DAGTraceMeter


def bind_view(
    trace: _DAGTraceMeter,
    fname: str,
    short: str,
    args: tuple[Any, ...],
    in_tensors: list[torch.Tensor],
    out_tensors: list[torch.Tensor],
    in_infos: list[TensorInfo],
) -> None:
    trace.n_views += 1
    r = trace.rec.setdefault(fname, {"count": 0, "flops": 0, "bytes": 0})
    r["count"] += 1
    if in_infos:
        root_id, p_nid, p_sid, _, is_p, is_min = in_infos[0]
        base_max = trace._root_bytes.get(root_id, 0)
        in0 = in_tensors[0] if in_tensors else None
        in0_id = id(in0) if in0 is not None else -1
        grad_active_v = (not trace.respect_grad_mode) or bool(torch.is_grad_enabled())
        cg0 = (
            False
            if (short == "detach" or not grad_active_v)
            else trace._tensor_carries_grad.get(in0_id, False)
        )
        tp0 = (
            False
            if (short == "detach" or not grad_active_v)
            else trace._tensor_trainable_param.get(in0_id, False)
        )
        in0_is_causal = root_id in trace._causal_mask_roots or (
            p_nid is not None and p_nid in trace._causal_mask_nodes
        )
        if in0_id in trace._mask_provenance:
            in0_mprov = trace._mask_provenance[in0_id]
        else:
            in0_mprov = trace._mask_provenance.get(root_id) or (
                trace._mask_node_provenance.get(p_nid) if p_nid is not None else None
            )
        in0_cfill = trace._const_fill_val.get(in0_id, trace._const_fill_val.get(root_id))
        in0_is_arange = in0_id in trace._arange_roots or root_id in trace._arange_roots
        in0_view_mut = bool(trace._tensor_view_mutated.get(in0_id, False))
        in0_gqa_pend = trace._gqa_expand_pending.get(in0_id)
        in0_gqa_src = trace._gqa_source.get(in0_id)
        for ot in out_tensors:
            oid = id(ot)
            trace._live_tensors.append(ot)
            nb = torch_meter._tensor_nbytes(ot)
            capped_nb = min(nb, base_max) if base_max else nb
            trace._tinfo[oid] = (root_id, p_nid, p_sid, capped_nb, is_p, is_min)
            trace._tensor_carries_grad[oid] = bool(
                cg0 and (ot.is_floating_point() or ot.is_complex())
            )
            trace._tensor_trainable_param[oid] = tp0

            # Classify whether this view preserves the exact last-2 (row, col) axis mapping
            preserves_last2 = False
            if in0 is not None:
                if short in ("alias", "detach", "contiguous"):
                    preserves_last2 = True
                elif short == "unsqueeze" and in0.dim() >= 2 and ot.dim() == in0.dim() + 1:
                    udim = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else 0
                    norm_u = udim % ot.dim()
                    preserves_last2 = norm_u <= ot.dim() - 3
                elif short == "squeeze" and in0.dim() >= 2 and ot.dim() >= 2:
                    preserves_last2 = tuple(in0.shape[-2:]) == tuple(
                        ot.shape[-2:]
                    ) and torch_meter._prod(in0.shape[:-2]) == torch_meter._prod(ot.shape[:-2])
                elif short in ("expand", "broadcast_to") and in0.dim() >= 2 and ot.dim() >= 2:
                    preserves_last2 = tuple(in0.shape[-2:]) == tuple(ot.shape[-2:])
                elif (
                    short in ("view", "reshape", "_unsafe_view")
                    and in0.dim() >= 2
                    and ot.dim() >= 2
                ):
                    preserves_last2 = tuple(in0.shape[-2:]) == tuple(
                        ot.shape[-2:]
                    ) and torch_meter._prod(in0.shape[:-2]) == torch_meter._prod(ot.shape[:-2])

            # Mask provenance is ALSO preserved by zero-start unit-step slices (e.g., mask[:T, :T])
            preserves_mask_orient = preserves_last2
            if (
                not preserves_mask_orient
                and short == "slice"
                and in0 is not None
                and in0.dim() >= 2
            ):
                s_start = args[2] if len(args) > 2 else 0
                s_step = args[4] if len(args) > 4 else 1
                if s_start in (None, 0) and s_step in (None, 1):
                    preserves_mask_orient = True

            trace._tensor_view_mutated[oid] = in0_view_mut or (not preserves_last2)
            if in0_is_causal and preserves_mask_orient:
                trace._causal_mask_roots.add(oid)
            if in0_mprov is not None:
                trace._mask_provenance[oid] = dict(in0_mprov) if preserves_mask_orient else None
            elif in0_id in trace._mask_provenance:
                trace._mask_provenance[oid] = None
            if in0_cfill is not None:
                trace._const_fill_val[oid] = in0_cfill
            if in0_is_arange and short in (
                "unsqueeze",
                "squeeze",
                "view",
                "reshape",
                "_unsafe_view",
                "alias",
                "detach",
                "contiguous",
            ):
                trace._arange_roots.add(oid)
            # Track GQA head expansion through expand + reshape/view/transpose
            if short == "expand" and in0 is not None and in0.dim() == ot.dim() and ot.dim() >= 4:
                in_sh = tuple(int(s) for s in in0.shape)
                out_sh = tuple(int(s) for s in ot.shape)
                # Pattern A: (B, H_kv, 1, N, D) -> (B, H_kv, G, N, D)
                if ot.dim() >= 5 and in_sh[-3] == 1 and out_sh[-3] > 1 and in_sh[-4] >= 1:
                    trace._gqa_expand_pending[oid] = (in_sh[-4], out_sh[-3], ot.dim() - 3)
                # Pattern B: MQA (B, 1, N, D) -> (B, G, N, D)
                elif ot.dim() == 4 and in_sh[-3] == 1 and out_sh[-3] > 1:
                    trace._gqa_expand_pending[oid] = (1, out_sh[-3], 1)
            elif in0_gqa_pend is not None:
                orig_h_kv, g_fac, exp_ax = in0_gqa_pend
                if ot.dim() == 4 and int(ot.shape[-3]) == orig_h_kv * g_fac:
                    trace._gqa_source[oid] = (orig_h_kv, g_fac, None)
                else:
                    trace._gqa_expand_pending[oid] = (orig_h_kv, g_fac, exp_ax)
            if in0_gqa_src is not None:
                trace._gqa_source[oid] = in0_gqa_src
            try:
                parent_range: tuple[int, int] | None = trace._tensor_range.get(in0_id)
                if parent_range is not None and short in {"t", "transpose", "permute"}:
                    # Axis permutation changes strides but touches the same bytes,
                    # including when the storage root is a sliced parameter.
                    trace._tensor_range[oid] = parent_range
                elif parent_range is not None and ot.is_contiguous():
                    # Intervals are relative to the captured tensor's first
                    # element, which can itself be a slice of a larger tensor.
                    root_sig: tuple[Any, ...] = trace._tensor_view_sig[root_id]
                    off_b = int(ot.storage_offset()) * int(ot.element_size()) - int(
                        root_sig[0]
                    ) * int(root_sig[3])
                    end_b = min(base_max, off_b + nb) if base_max else (off_b + nb)
                    trace._tensor_range[oid] = (off_b, end_b) if end_b >= off_b else None
                else:
                    trace._tensor_range[oid] = None
                trace._tensor_view_sig[oid] = (
                    int(ot.storage_offset()),
                    tuple(int(s) for s in ot.shape),
                    tuple(int(s) for s in ot.stride()),
                    int(ot.element_size()),
                )
            except Exception:
                trace._tensor_range[oid] = None


def mask_origin(
    trace: _DAGTraceMeter, call: Packet, node_attrs: dict[str, Any]
) -> tuple[dict[str, Any] | None, float | None]:
    short: str = call.short
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    in_infos: list[TensorInfo] = call.bindings

    # Track constant-fill tensors and structured triangular mask provenance (orientation, diagonal, polarity, fill)
    def _is_neginf_val(v: Any) -> bool:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        return float(v) == float("-inf")

    def _get_mprov(t_obj: Any, info_t: tuple[Any, ...] | None = None) -> dict[str, Any] | None:
        if not torch.is_tensor(t_obj):
            return None
        tid_m = id(t_obj)
        if tid_m in trace._mask_provenance:
            return trace._mask_provenance[tid_m]
        if info_t is not None:
            if info_t[0] in trace._mask_provenance:
                return trace._mask_provenance[info_t[0]]
            if info_t[1] is not None:
                return trace._mask_node_provenance.get(info_t[1])
        return None

    out_cfill: Any = None
    if short in ("ones", "ones_like"):
        out_cfill = 1.0
    elif short in ("zeros", "zeros_like"):
        out_cfill = 0.0
    elif short in ("full", "full_like"):
        fv = kwargs.get("fill_value", args[1] if len(args) > 1 else None)
        if isinstance(fv, (int, float, bool)):
            out_cfill = float(fv) if not isinstance(fv, bool) else (1.0 if fv else 0.0)
    elif short == "scalar_tensor":
        fv = args[0] if args else None
        if isinstance(fv, (int, float, bool)):
            out_cfill = float(fv) if not isinstance(fv, bool) else (1.0 if fv else 0.0)
    elif short in ("to", "_to_copy", "type_as", "clone") and in_tensors:
        in0_fv = trace._const_fill_val.get(id(in_tensors[0]))
        if in0_fv is not None:
            out_cfill = in0_fv

    out_mprov: dict[str, Any] | None = None
    is_tri_mask_op = short in ("triu", "tril", "triu_", "tril_")
    if is_tri_mask_op:
        diag = int(
            kwargs.get("diagonal", args[1] if len(args) > 1 and isinstance(args[1], int) else 0)
        )
        base_v = trace._const_fill_val.get(id(in_tensors[0])) if in_tensors else None
        if short in ("triu", "triu_"):
            if diag == 1 and base_v is not None and _is_neginf_val(base_v):
                out_mprov = {"kind": "upper_strict_neginf", "diag": 1, "base_fill": float(base_v)}
            elif diag == 1 and base_v is not None and base_v != 0:
                out_mprov = {"kind": "upper_strict", "diag": 1, "base_fill": base_v}
            else:
                out_mprov = {"kind": "triu", "diag": diag, "base_fill": base_v}
        else:
            if diag == 0 and base_v is not None and base_v != 0:
                out_mprov = {"kind": "lower_incl", "diag": 0, "base_fill": base_v}
            else:
                out_mprov = {"kind": "tril", "diag": diag, "base_fill": base_v}
    elif short in ("lt", "le", "gt", "ge") and len(in_tensors) >= 2:
        a0_ar = id(in_tensors[0]) in trace._arange_roots or in_infos[0][0] in trace._arange_roots
        a1_ar = id(in_tensors[1]) in trace._arange_roots or in_infos[1][0] in trace._arange_roots
        if a0_ar and a1_ar and in_tensors[0].dim() >= 2 and in_tensors[1].dim() >= 2:
            sh0, sh1 = in_tensors[0].shape, in_tensors[1].shape
            row_vs_col = int(sh0[-1]) == 1 and int(sh1[-2]) == 1
            col_vs_row = int(sh0[-2]) == 1 and int(sh1[-1]) == 1
            if row_vs_col:
                kmap = {
                    "lt": ("upper_strict", 1),
                    "ge": ("lower_incl", 0),
                    "gt": ("lower_strict", -1),
                    "le": ("upper_incl", 0),
                }
                mk, md = kmap[short]
                out_mprov = {"kind": mk, "diag": md, "base_fill": 1.0}
                is_tri_mask_op = True
            elif col_vs_row:
                kmap = {
                    "gt": ("upper_strict", 1),
                    "le": ("lower_incl", 0),
                    "lt": ("lower_strict", -1),
                    "ge": ("upper_incl", 0),
                }
                mk, md = kmap[short]
                out_mprov = {"kind": mk, "diag": md, "base_fill": 1.0}
                is_tri_mask_op = True
    elif short in ("logical_not", "bitwise_not") and in_tensors:
        mp0 = _get_mprov(in_tensors[0], in_infos[0])
        if mp0 is not None:
            flip_map = {
                "upper_strict": ("lower_incl", 0),
                "lower_incl": ("upper_strict", 1),
                "upper_incl": ("lower_strict", -1),
                "lower_strict": ("upper_incl", 0),
            }
            if mp0.get("kind") in flip_map:
                fk, fd = flip_map[mp0["kind"]]
                out_mprov = {"kind": fk, "diag": fd, "base_fill": 1.0}
    elif short in ("eq", "ne") and len(in_tensors) == 1:
        mp0 = _get_mprov(in_tensors[0], in_infos[0])
        cmp_val = args[1] if len(args) > 1 else None
        if (
            mp0 is not None
            and mp0.get("base_fill") in (1, 1.0, True)
            and isinstance(cmp_val, (bool, int, float))
            and cmp_val in (False, True, 0, 1, 0.0, 1.0)
        ):
            is_zero = (cmp_val is False) or (cmp_val == 0)
            is_one = (cmp_val is True) or (cmp_val == 1)
            want_flip = (short == "eq" and is_zero) or (short == "ne" and is_one)
            want_keep = (short == "eq" and is_one) or (short == "ne" and is_zero)
            if want_flip:
                flip_map = {"upper_strict": ("lower_incl", 0), "lower_incl": ("upper_strict", 1)}
                if mp0.get("kind") in flip_map:
                    fk, fd = flip_map[mp0["kind"]]
                    out_mprov = {"kind": fk, "diag": fd, "base_fill": 1.0}
            elif want_keep:
                out_mprov = dict(mp0)
    elif short in ("to", "_to_copy", "type_as", "clone") and in_tensors:
        mp0 = _get_mprov(in_tensors[0], in_infos[0])
        if mp0 is not None:
            out_mprov = dict(mp0)

    if out_mprov is not None:
        node_attrs["mask_provenance"] = dict(out_mprov)
        if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
            node_attrs["is_triangular_mask"] = True

    # Verify exact causal mask polarity, exact spatial shape match (no [1,N]->[N,N] broadcast!), & exact -inf fill
    is_verified_causal_op = False
    if (
        short in ("masked_fill", "masked_fill_")
        and len(args) >= 3
        and torch.is_tensor(args[0])
        and torch.is_tensor(args[1])
    ):
        scores_t, mask_t = args[0], args[1]
        mp_m = _get_mprov(mask_t, in_infos[1] if len(in_infos) > 1 else None)
        fv = args[2]
        if torch.is_tensor(fv):
            fv = trace._const_fill_val.get(id(fv))
        if isinstance(fv, (int, float, bool)):
            node_attrs["mask_fill_val"] = fv
        shape_ok = (
            scores_t.dim() >= 2
            and mask_t.dim() >= 2
            and tuple(int(s) for s in mask_t.shape[-2:])
            == tuple(int(s) for s in scores_t.shape[-2:])
        )
        if (
            shape_ok
            and mp_m is not None
            and mp_m.get("kind") == "upper_strict"
            and _is_neginf_val(fv)
        ):
            is_verified_causal_op = True
    elif short == "where" and len(args) >= 3 and torch.is_tensor(args[0]):
        cond_t = args[0]
        mp_c = _get_mprov(cond_t, in_infos[0] if in_infos else None)
        x_v = trace._const_fill_val.get(id(args[1])) if torch.is_tensor(args[1]) else args[1]
        y_v = trace._const_fill_val.get(id(args[2])) if torch.is_tensor(args[2]) else args[2]
        if isinstance(y_v, (int, float, bool)):
            node_attrs["mask_fill_val"] = y_v
            node_attrs["mask_fill_branch"] = "false"
        elif isinstance(x_v, (int, float, bool)):
            node_attrs["mask_fill_val"] = x_v
            node_attrs["mask_fill_branch"] = "true"
        if mp_c is not None and cond_t.dim() >= 2:
            cond_rc = tuple(int(s) for s in cond_t.shape[-2:])
            if (
                mp_c.get("kind") == "lower_incl"
                and _is_neginf_val(y_v)
                and torch.is_tensor(args[1])
                and args[1].dim() >= 2
                and tuple(int(s) for s in args[1].shape[-2:]) == cond_rc
            ) or (
                mp_c.get("kind") == "upper_strict"
                and _is_neginf_val(x_v)
                and torch.is_tensor(args[2])
                and args[2].dim() >= 2
                and tuple(int(s) for s in args[2].shape[-2:]) == cond_rc
            ):
                is_verified_causal_op = True
    elif short == "add" and len(in_tensors) >= 2:
        t_a, t_b = in_tensors[0], in_tensors[1]
        add_shape_ok = (
            t_a.dim() >= 2
            and t_b.dim() >= 2
            and tuple(int(s) for s in t_a.shape[-2:]) == tuple(int(s) for s in t_b.shape[-2:])
        )
        if add_shape_ok:
            for idx_i, t_in in enumerate(in_tensors[:2]):
                mp_a = _get_mprov(t_in, in_infos[idx_i])
                if mp_a is not None and mp_a.get("kind") == "upper_strict_neginf":
                    is_verified_causal_op = True
                    break
    if is_verified_causal_op:
        node_attrs["is_verified_causal_mask_op"] = True
        node_attrs["has_triangular_mask_input"] = True

    return out_mprov, out_cfill


def grouped_heads(
    trace: _DAGTraceMeter, call: Packet, node_attrs: dict[str, Any]
) -> tuple[int, int] | None:
    short: str = call.short
    args: tuple[Any, ...] = call.args
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    # Strict GQA expansion tracking: ONLY contiguous block-repeat (never arbitrary index_select or non-MQA repeat!)
    gqa_emitted_src: tuple[int, int] | None = None
    if short in ("clone", "contiguous", "_to_copy", "copy_") and in_tensors:
        pend = trace._gqa_expand_pending.get(id(in_tensors[0]))
        if pend is not None:
            gqa_emitted_src = (pend[0], pend[1])
            node_attrs["gqa_expand_clone"] = {"h_kv": pend[0], "gqa_group": pend[1]}
    elif short == "repeat_interleave" and in_tensors and out_tensors:
        t_in0, t_out0 = in_tensors[0], out_tensors[0]
        if t_in0.dim() >= 4 and t_out0.dim() >= 4:
            in_h = int(t_in0.shape[-3])
            out_h = int(t_out0.shape[-3])
            if in_h > 0 and out_h > in_h and out_h % in_h == 0:
                gqa_emitted_src = (in_h, out_h // in_h)
                node_attrs["gqa_expand_clone"] = {"h_kv": in_h, "gqa_group": out_h // in_h}
    elif short == "repeat" and in_tensors and out_tensors:
        # repeat() is contiguous block-repeat ONLY for MQA (`in_h == 1`), not interleaved `in_h > 1`
        t_in0, t_out0 = in_tensors[0], out_tensors[0]
        if (
            t_in0.dim() >= 4
            and t_out0.dim() >= 4
            and int(t_in0.shape[-3]) == 1
            and int(t_out0.shape[-3]) > 1
        ):
            out_h = int(t_out0.shape[-3])
            gqa_emitted_src = (1, out_h)
            node_attrs["gqa_expand_clone"] = {"h_kv": 1, "gqa_group": out_h}
    elif short == "index_select" and len(in_tensors) >= 2 and out_tensors:
        t_in0, idx_t, t_out0 = in_tensors[0], in_tensors[1], out_tensors[0]
        sel_dim = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else -999
        norm_sel_dim = (sel_dim % t_in0.dim()) if t_in0.dim() > 0 else -1
        if (
            t_in0.dim() >= 4
            and t_out0.dim() >= 4
            and norm_sel_dim == t_in0.dim() - 3
            and idx_t.device.type != "meta"
            and not getattr(idx_t, "_is_fake_tensor", False)
        ):
            in_h = int(t_in0.shape[-3])
            out_h = int(t_out0.shape[-3])
            if in_h > 0 and out_h > in_h and out_h % in_h == 0:
                g_fac = out_h // in_h
                try:
                    expected_idx = [h for h in range(in_h) for _ in range(g_fac)]
                    if idx_t.dim() == 1 and idx_t.tolist() == expected_idx:
                        gqa_emitted_src = (in_h, g_fac)
                        node_attrs["gqa_expand_clone"] = {"h_kv": in_h, "gqa_group": g_fac}
                except Exception:
                    pass

    return gqa_emitted_src
