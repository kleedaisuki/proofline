"""Lower PyTorch dispatch metadata to numeric operator-work facts."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch

from proofline.graph.operator_policy import OperatorRule, rule_for, work


def _short_op_name(func_name: str) -> str:
    if "." in func_name:
        parts: list[str] = func_name.split(".")
        return parts[1] if len(parts) > 1 else func_name
    return func_name


def _classify_op(func_name: str) -> str:
    if func_name.startswith("prim."):
        return "prim"
    return rule_for(_short_op_name(func_name)).kind


def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_tensors(val)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _prod(shape: Any) -> int:
    p: int = 1
    for v in shape:
        p *= int(v)
    return p


def _complex_pair_mul_factor(a: torch.Tensor, b: torch.Tensor) -> int:
    ca, cb = a.is_complex(), b.is_complex()
    if ca and cb:
        return 4
    if ca or cb:
        return 2
    return 1


def _op_flops(
    func_name: str, kind: str, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any
) -> int:
    short: str = _short_op_name(func_name)
    out_t: torch.Tensor | None = next(_iter_tensors(out), None)
    if out_t is None:
        return 0
    tensors_in: list[torch.Tensor] = list(_iter_tensors(args))
    out_el: int = int(out_t.numel())

    rule: OperatorRule = rule_for(short)
    if rule.cost is not None:
        inputs: int = int(tensors_in[0].numel()) if tensors_in else 0
        complex_values: bool = out_t.is_complex() or any(
            t.is_complex() for t in tensors_in
        )
        complex_pair: bool = (
            len(tensors_in) >= 2
            and tensors_in[0].is_complex()
            and tensors_in[1].is_complex()
        )
        return int(
            rule.cost.evaluate((inputs, out_el, int(complex_values), int(complex_pair)))
        )

    if kind == "fft" and tensors_in:
        x0: torch.Tensor = tensors_in[0]
        dims: Any = kwargs.get(
            "dim",
            args[1] if len(args) > 1 and isinstance(args[1], (list, tuple)) else None,
        )
        shape: torch.Size = (
            x0.shape if x0.is_complex() != out_t.is_complex() else out_t.shape
        )
        size: int = (
            math.prod(max(1, int(shape[int(d) % len(shape)])) for d in dims)
            if dims
            else (int(shape[-1]) if shape else 2)
        )
        elements: int = out_el if x0.is_complex() else int(x0.numel())
        return int(
            work(
                "fft",
                size=size,
                elements=elements,
                complex_pair=int(x0.is_complex() and out_t.is_complex()),
            )
        )

    if kind == "gemm" and len(tensors_in) >= 2:
        offset: int = int(short in ("addmm", "baddbmm"))
        if (
            short in ("mm", "matmul", "addmm", "bmm", "baddbmm", "linear", "mv", "dot")
            and len(tensors_in) > offset + 1
        ):
            lhs: torch.Tensor
            rhs: torch.Tensor
            lhs, rhs = tensors_in[offset : offset + 2]
            width: int = (
                1
                if rhs.ndim == 1
                else int(rhs.shape[0] if short == "linear" else rhs.shape[-1])
            )
            adds: int = offset * out_el * (2 if out_t.is_complex() else 1)
            return int(
                work(
                    "contraction",
                    macs=lhs.numel() * width,
                    factor=_complex_pair_mul_factor(lhs, rhs),
                    adds=adds,
                )
            )

    if kind in ("conv", "deform_conv") and len(tensors_in) >= 2:
        return _convolution_work(kind, args, kwargs, tensors_in, out_t)

    if kind == "sdpa" and len(tensors_in) >= 2:
        q: torch.Tensor
        k: torch.Tensor
        q, k = tensors_in[:2]
        causal: bool = bool(kwargs.get("is_causal", False)) or (
            len(args) > 5 and isinstance(args[5], bool) and args[5]
        )
        pairs: float = _prod(q.shape[:-1]) * int(k.shape[-2]) * (0.5 if causal else 1)
        return int(
            work(
                "attention_dot",
                pairs=pairs,
                qk=int(q.shape[-1]),
                value=int(q.shape[-1]),
            )
        )

    if kind == "linalg_decomp" and tensors_in:
        return _linalg_work(short, args, kwargs, tensors_in, out_t)

    if kind == "cdist" and len(tensors_in) >= 2:
        return _distance_work(short, args, kwargs, tensors_in, out_t)

    if kind == "scatter_atomic" and tensors_in:
        n_upd, _, is_accum, _ = _scatter_domain_info(
            short, args, kwargs, tensors_in, out_t
        )
        return int(n_upd) if is_accum else 0

    return _registered_work(short, args, kwargs, out)


def _registered_work(
    short: str, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any
) -> int:
    # Let PyTorch's registry model new operators with no local packet rule.
    try:
        from torch.utils.flop_counter import flop_registry

        packet: Any = getattr(torch.ops.aten, short, None)
        fn: Any = flop_registry.get(packet) if packet is not None else None
        if fn is not None:
            measured: Any = fn(*args, **kwargs, out_val=out)
            if isinstance(measured, (int, float)) and measured > 0:
                return int(measured)
    except (
        AttributeError,
        ImportError,
        NotImplementedError,
        TypeError,
        RuntimeError,
        ValueError,
    ):
        # Extensions and PyTorch versions expose different registries and signatures.
        pass
    return 0


def _linalg_work(
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    tensors_in: list[torch.Tensor],
    out_t: torch.Tensor,
) -> int:
    a0: torch.Tensor = tensors_in[0]
    cf: int = 4 if a0.is_complex() else 1
    b_sz: int = _prod(a0.shape[:-2]) if a0.dim() > 2 else 1
    m_d: int = int(a0.shape[-2]) if a0.dim() >= 2 else 1
    n_d: int = int(a0.shape[-1]) if a0.dim() >= 2 else 1
    p_min: int
    q_max: int
    p_min, q_max = min(m_d, n_d), max(m_d, n_d)
    if "qr" in short:
        mode: str = str(
            kwargs.get(
                "mode",
                args[1] if len(args) > 1 and isinstance(args[1], str) else "reduced",
            )
        ).lower()
        qr: str = mode if mode in ("r", "complete") else "reduced"
        return int(cf * b_sz * max(1.0, work(f"qr_{qr}", m=m_d, n=n_d)))
    if "svd" in short:
        full_m: bool = bool(
            kwargs.get(
                "full_matrices",
                args[1] if len(args) > 1 and isinstance(args[1], bool) else True,
            )
        )
        comp_uv: bool = bool(
            kwargs.get(
                "compute_uv",
                args[2] if len(args) > 2 and isinstance(args[2], bool) else True,
            )
        )
        svd: str = "values" if not comp_uv else ("full" if full_m else "reduced")
        return int(cf * b_sz * max(1.0, work(f"svd_{svd}", p=p_min, q=q_max)))
    if "cholesky" in short:
        return int(cf * b_sz * max(1.0, work("cholesky", n=n_d)))
    b_out: int = _prod(out_t.shape[:-2]) if out_t.dim() > 2 else b_sz
    if "triangular" in short and len(tensors_in) >= 2:
        if short == "triangular_solve":
            b_mat, a_mat = tensors_in[0], tensors_in[1]
            n_tri = int(a_mat.shape[-1]) if a_mat.dim() >= 2 else 1
            k_rhs = int(b_mat.shape[-1]) if b_mat.dim() >= 2 else 1
        else:
            a_mat, b_mat = tensors_in[0], tensors_in[1]
            n_tri = int(a_mat.shape[-1]) if a_mat.dim() >= 2 else 1
            left = bool(
                kwargs.get(
                    "left",
                    args[3] if len(args) > 3 and isinstance(args[3], bool) else True,
                )
            )
            if b_mat.dim() < 2 or out_t.dim() < 2:
                k_rhs = 1
            else:
                k_rhs = int(out_t.shape[-1]) if left else int(out_t.shape[-2])
        return int(cf * b_out * max(1.0, work("triangular", n=n_tri, rhs=k_rhs)))
    if "eigh" in short or "inv" in short:
        return int(cf * b_sz * max(1.0, work("inverse", n=n_d)))
    if "solve" in short and len(tensors_in) >= 2:
        b_mat = tensors_in[1]
        left = bool(
            kwargs.get(
                "left",
                args[2] if len(args) > 2 and isinstance(args[2], bool) else True,
            )
        )
        if b_mat.dim() < 2 or out_t.dim() < 2:
            k_rhs = 1
        else:
            k_rhs = int(out_t.shape[-1]) if left else int(out_t.shape[-2])
        w_lu: float = work(
            "linear_solve", n=n_d, rhs=k_rhs, lu=int("lu_solve" in short)
        )
        return int(cf * b_out * max(1.0, w_lu))
    return int(cf * b_sz * max(1.0, work("lu", n=n_d)))


def _distance_work(
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    tensors_in: list[torch.Tensor],
    out_t: torch.Tensor,
) -> int:
    x1: torch.Tensor
    x2: torch.Tensor
    x1, x2 = tensors_in[0], tensors_in[1]
    n_pairs: int = max(1, int(out_t.numel()))
    d_f: int = int(x1.shape[-1]) if x1.dim() >= 1 else 1
    p_norm: float = (
        2.0
        if short == "_euclidean_dist"
        else float(
            kwargs.get(
                "p",
                args[2] if len(args) > 2 and isinstance(args[2], (int, float)) else 2.0,
            )
        )
    )
    comp_mode: Any = kwargs.get("compute_mode", args[3] if len(args) > 3 else None)
    if short == "_euclidean_dist" or (p_norm == 2.0 and comp_mode in (None, 0, 1)):
        n1: int = int(x1.numel()) // max(1, d_f)
        n2: int = int(x2.numel()) // max(1, d_f)
        return int(work("distance_mm", pairs=n_pairs, d=d_f, x=n1, y=n2))
    if p_norm in (0.0, 1.0) or math.isinf(p_norm):
        return int(work("distance_l1", pairs=n_pairs, d=d_f))
    if p_norm == 2.0:
        return int(work("distance_l2", pairs=n_pairs, d=d_f))
    return int(work("distance_lp", pairs=n_pairs, d=d_f))


def _convolution_work(
    kind: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    tensors_in: list[torch.Tensor],
    out_t: torch.Tensor,
) -> int:
    out_el: int = int(out_t.numel())
    x: torch.Tensor
    w: torch.Tensor
    x, w = tensors_in[:2]
    ks: int = _prod(w.shape[2:])
    transposed: bool = kind == "conv" and bool(
        kwargs.get(
            "transposed",
            args[6] if len(args) > 6 and isinstance(args[6], bool) else False,
        )
    )
    macs: int = (int(x.numel()) if transposed else out_el) * int(w.shape[1]) * ks
    flops: float = work(
        "contraction", macs=macs, factor=_complex_pair_mul_factor(x, w), adds=0
    )
    if kind == "deform_conv":
        spatial: int = out_el // max(1, int(x.shape[0]) * int(out_t.shape[1]))
        masked: bool = (
            args[13]
            if len(args) > 13 and isinstance(args[13], bool)
            else len(tensors_in) >= 4
        )
        flops += work(
            "interpolation",
            samples=int(x.shape[0] * x.shape[1]) * spatial * ks,
            masked=int(masked),
        )
    return int(flops)


def _scatter_domain_info(
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    in_tensors: list[torch.Tensor],
    out_t: torch.Tensor | None = None,
) -> tuple[int, int, bool, tuple[int, int]]:
    """Return `(n_updated_elems, total_unfused_bytes, is_accumulating_rmw, (src_updates, dst_slots))`."""
    if not in_tensors:
        return 0, 0, False, (0, 1)
    dst_t: torch.Tensor = in_tensors[0]
    elem_b: int = int(dst_t.element_size())
    dst_el: int = max(1, int(dst_t.numel()))
    dst_b: int = _tensor_nbytes(dst_t)
    is_inplace: bool = short.endswith("_")

    if (
        short in ("scatter_add", "scatter_add_", "scatter_reduce", "scatter_reduce_")
        and len(in_tensors) >= 3
    ):
        dim = int(
            kwargs.get(
                "dim", args[1] if len(args) > 1 and isinstance(args[1], int) else 0
            )
        )
        idx_t = in_tensors[1]
        src_t = in_tensors[2]
        n_upd = min(int(idx_t.numel()), int(src_t.numel()))
        upd_b = n_upd * elem_b
        idx_b = _tensor_nbytes(idx_t)
        dst_axis = (
            max(1, int(dst_t.shape[dim]))
            if dst_t.dim() > 0 and -dst_t.dim() <= dim < dst_t.dim()
            else 1
        )
        idx_axis = (
            int(idx_t.shape[dim])
            if idx_t.dim() > 0 and -idx_t.dim() <= dim < idx_t.dim()
            else max(1, n_upd)
        )
        total_b = (idx_b + 3 * upd_b) if is_inplace else (idx_b + upd_b + 2 * dst_b)
        return n_upd, total_b, True, (max(0, idx_axis), dst_axis)

    if short in ("index_add", "index_add_") and len(in_tensors) >= 3:
        dim = int(
            kwargs.get(
                "dim", args[1] if len(args) > 1 and isinstance(args[1], int) else 0
            )
        )
        idx_t = in_tensors[1]
        src_t = in_tensors[2]
        dst_axis = (
            max(1, int(dst_t.shape[dim]))
            if dst_t.dim() > 0 and -dst_t.dim() <= dim < dst_t.dim()
            else 1
        )
        slice_el = dst_el // dst_axis
        k_idx = int(idx_t.numel())
        n_upd = min(int(src_t.numel()), k_idx * slice_el)
        upd_b = n_upd * elem_b
        idx_b = _tensor_nbytes(idx_t)
        total_b = (idx_b + 3 * upd_b) if is_inplace else (idx_b + upd_b + 2 * dst_b)
        return n_upd, total_b, True, (k_idx, dst_axis)

    val_t: torch.Tensor = in_tensors[-1]
    idx_list = list(_iter_tensors(args[1])) if len(args) > 1 else in_tensors[1:-1]
    accumulate: bool = bool(
        kwargs.get(
            "accumulate",
            args[3] if len(args) > 3 and isinstance(args[3], bool) else False,
        )
    )
    idx_b: int = sum(_tensor_nbytes(t) for t in idx_list)
    if idx_list:
        any_bool = any(t.dtype == torch.bool for t in idx_list)
        if any_bool:
            k_idx = max(1, int(idx_list[0].numel()))
            n_upd = dst_el
            dst_slots = dst_el
        else:
            bcast_shape = torch.broadcast_shapes(
                *(tuple(int(s) for s in t.shape) for t in idx_list)
            )
            k_idx = _prod(bcast_shape)
            n_indexed_dims = min(dst_t.dim(), len(idx_list))
            indexed_domain = (
                _prod(dst_t.shape[:n_indexed_dims]) if n_indexed_dims > 0 else 1
            )
            trailing_el = dst_el // max(1, indexed_domain)
            n_upd = k_idx * trailing_el
            dst_slots = max(1, indexed_domain)
    else:
        k_idx = 1
        n_upd = dst_el
        dst_slots = 1
    val_read_b: int = min(_tensor_nbytes(val_t), n_upd * elem_b)
    upd_b: int = n_upd * elem_b
    if is_inplace:
        total_b = idx_b + val_read_b + (2 * upd_b if accumulate else upd_b)
    else:
        total_b = idx_b + val_read_b + 2 * dst_b
    return n_upd, total_b, accumulate, (k_idx, dst_slots)
