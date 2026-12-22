"""NumPy storage identity and layout-preserving copy operations."""

from __future__ import annotations

from typing import Any

import torch

from proofline.experiments.measurement.storage import _storage_identity_key

_CAST_FAILED = object()


def _np_byte_bounds(np_mod: Any, arr: Any) -> tuple[int, int]:
    """Return `(lo, hi)` byte bounds for a NumPy array across NumPy 1.x and 2.x."""
    au = getattr(getattr(np_mod, "lib", None), "array_utils", None)
    fn = getattr(au, "byte_bounds", None) or getattr(np_mod, "byte_bounds", None)
    if fn is not None:
        lo_b, hi_b = fn(arr)
        return int(lo_b), int(hi_b)
    ptr = int(arr.__array_interface__["data"][0])
    if arr.size == 0:
        return ptr, ptr
    lo = ptr
    hi = ptr
    for dim, st in zip(arr.shape, arr.strides):
        span = (int(dim) - 1) * int(st)
        if span < 0:
            lo += span
        else:
            hi += span
    return lo, hi + int(arr.itemsize)


def _numpy_root_base(arr: Any, np_mod: Any) -> Any:
    """Walk `.base` chain to the outermost owning `np.ndarray`."""
    cur = arr
    seen_b: set[int] = set()
    while isinstance(getattr(cur, "base", None), np_mod.ndarray):
        nxt = cur.base
        nid = id(nxt)
        if nid in seen_b:
            break
        seen_b.add(nid)
        cur = nxt
    return cur


def _numpy_storage_key_and_offset(arr: Any, np_mod: Any) -> tuple[tuple[Any, ...] | None, int]:
    """Return `(storage_identity_key, byte_offset_from_root)` for a non-object NumPy array."""
    try:
        root = _numpy_root_base(arr, np_mod)
        a_ptr = int(arr.__array_interface__["data"][0])
        r_base = getattr(root, "base", None)
        if torch.is_tensor(r_base):
            st_k = _storage_identity_key(r_base)
            st_ptr = int(r_base.untyped_storage().data_ptr())
            if st_k is not None:
                return st_k, (a_ptr - st_ptr if arr.size > 0 else 0)
        if r_base is not None:
            try:
                mv = memoryview(r_base).cast("B")
                base_u8 = np_mod.frombuffer(mv, dtype=np_mod.uint8)
                base_ptr = int(base_u8.__array_interface__["data"][0])
                base_n = int(base_u8.nbytes)
                a_lo, a_hi = _np_byte_bounds(np_mod, arr)
                off_b = a_ptr - base_ptr
                if (base_n == 0 and arr.size == 0) or (
                    base_n > 0 and a_lo >= base_ptr and a_hi <= base_ptr + base_n and 0 <= off_b <= base_n
                ):
                    return ("np_buf", id(r_base), base_ptr, base_n), (off_b if arr.size > 0 else 0)
            except Exception:
                pass
        r_lo, r_hi = _np_byte_bounds(np_mod, root)
        off = (a_ptr - r_lo) if (r_hi > r_lo and arr.size > 0) else 0
        return ("np_st", id(root), r_lo, r_hi), off
    except Exception:
        return None, 0


def _clone_ndarray_preserve_storage(
    arr: Any,
    np_mod: Any,
    storage_memo: dict[tuple[Any, ...], Any],
    keepalive: list[Any] | None = None,
    *,
    fail_on_unpreservable: bool = False,
) -> Any:
    """Clone a non-object NumPy array while preserving shared buffer views (including non-contiguous/buffer-backed roots), strides, offsets, and writeable flags."""
    try:
        root = _numpy_root_base(arr, np_mod)
        if keepalive is not None:
            keepalive.append(root)
        a_ptr = int(arr.__array_interface__["data"][0])
        a_lo, a_hi = _np_byte_bounds(np_mod, arr)
        r_base = getattr(root, "base", None)
        if torch.is_tensor(r_base):
            tb = r_base
            if keepalive is not None:
                keepalive.append(tb)
            st = tb.untyped_storage()
            st_k = _storage_identity_key(tb)
            st_ptr = int(st.data_ptr())
            st_nbytes = int(st.nbytes())
            off = a_ptr - st_ptr
            if (
                st_k is not None
                and (
                    (st_nbytes == 0 and arr.size == 0)
                    or (st_nbytes > 0 and a_lo >= st_ptr and a_hi <= st_ptr + st_nbytes and 0 <= off <= st_nbytes)
                )
            ):
                skey_t = ("raw", st_k, "cpu")
                c_u8_t = storage_memo.get(skey_t)
                if c_u8_t is None and tb.device.type == "cpu" and st_nbytes > 0 and st_ptr != 0:
                    c_u8_t = storage_memo.get(("cpu_span", st_ptr, st_nbytes))
                    if c_u8_t is not None:
                        storage_memo[skey_t] = c_u8_t
                if c_u8_t is None:
                    if st_nbytes == 0:
                        c_u8_t = torch.empty((0,), dtype=torch.uint8)
                    else:
                        c_u8_t = (
                            torch.empty(0, dtype=torch.uint8, device=tb.device)
                            .set_(st, 0, (st_nbytes,), (1,))
                            .detach()
                            .cpu()
                            .clone()
                        )
                    storage_memo[skey_t] = c_u8_t
                    if tb.device.type == "cpu" and st_nbytes > 0 and st_ptr != 0:
                        storage_memo.setdefault(("cpu_span", st_ptr, st_nbytes), c_u8_t)
                buf_u8 = c_u8_t.numpy()
                out_tv = np_mod.ndarray(
                    shape=arr.shape,
                    dtype=arr.dtype,
                    buffer=buf_u8,
                    offset=max(0, off),
                    strides=arr.strides,
                )
                if not arr.flags.writeable:
                    out_tv.flags.writeable = False
                return out_tv
        elif r_base is not None:
            if keepalive is not None:
                keepalive.append(r_base)
            try:
                mv = memoryview(r_base).cast("B")
                base_u8 = np_mod.frombuffer(mv, dtype=np_mod.uint8)
                base_ptr = int(base_u8.__array_interface__["data"][0])
                base_n = int(base_u8.nbytes)
                off_b = a_ptr - base_ptr
                if (base_n == 0 and arr.size == 0) or (
                    base_n > 0 and a_lo >= base_ptr and a_hi <= base_ptr + base_n and 0 <= off_b <= base_n
                ):
                    bkey_b = ("np_buf", id(r_base), base_ptr, base_n)
                    buf_u8 = storage_memo.get(bkey_b)
                    if buf_u8 is None:
                        buf_u8 = base_u8.copy()
                        storage_memo[bkey_b] = buf_u8
                    out_bv = np_mod.ndarray(
                        shape=arr.shape,
                        dtype=arr.dtype,
                        buffer=buf_u8,
                        offset=max(0, off_b),
                        strides=arr.strides,
                    )
                    if not arr.flags.writeable:
                        out_bv.flags.writeable = False
                    return out_bv
            except Exception:
                pass
        r_lo, r_hi = _np_byte_bounds(np_mod, root)
        nbytes_r = max(0, r_hi - r_lo)
        off = a_ptr - r_lo
        can_view = (
            (nbytes_r == 0 and arr.size == 0)
            or (
                nbytes_r > 0
                and a_lo >= r_lo
                and a_hi <= r_hi
                and 0 <= off <= nbytes_r
            )
        )
        if not can_view:
            if fail_on_unpreservable:
                return _CAST_FAILED
            out_cp = arr.copy()
            if not arr.flags.writeable:
                out_cp.flags.writeable = False
            return out_cp
        bkey = ("np_root", id(root), r_lo, r_hi)
        span_key_r = ("cpu_span", r_lo, nbytes_r) if (nbytes_r > 0 and r_lo != 0) else None
        buf_u8 = storage_memo.get(bkey)
        if buf_u8 is None and span_key_r is not None:
            c_u8_span = storage_memo.get(span_key_r)
            if c_u8_span is not None:
                buf_u8 = c_u8_span.numpy()
                storage_memo[bkey] = buf_u8
        if buf_u8 is None:
            if nbytes_r == 0:
                buf_u8 = np_mod.empty((0,), dtype=np_mod.uint8)
            else:
                c_u8_r = torch.empty((nbytes_r,), dtype=torch.uint8)
                buf_u8 = c_u8_r.numpy()
                if (root.flags.c_contiguous or root.flags.f_contiguous) and int(root.nbytes) == nbytes_r:
                    src_u8 = root.reshape(-1).view(np_mod.uint8) if root.flags.c_contiguous else root.T.reshape(-1).view(np_mod.uint8)
                    buf_u8[:] = src_u8
                else:
                    buf_u8.fill(0)
                    r_ptr = int(root.__array_interface__["data"][0])
                    dst_root = np_mod.ndarray(
                        shape=root.shape,
                        dtype=root.dtype,
                        buffer=buf_u8,
                        offset=max(0, r_ptr - r_lo),
                        strides=root.strides,
                    )
                    try:
                        if root.dtype.names and (not root.dtype.hasobject) and int(root.dtype.itemsize) > 0:
                            v_dt_r = np_mod.dtype(f"V{int(root.dtype.itemsize)}")
                            np_mod.copyto(dst_root.view(v_dt_r), np_mod.ndarray.view(root, np_mod.ndarray).view(v_dt_r))
                        else:
                            np_mod.copyto(dst_root, root)
                    except Exception:
                        for ix_r in np_mod.ndindex(root.shape):
                            dst_root[ix_r] = root[ix_r]
                if span_key_r is not None:
                    storage_memo[span_key_r] = c_u8_r
            storage_memo[bkey] = buf_u8
        out_v = np_mod.ndarray(
            shape=arr.shape,
            dtype=arr.dtype,
            buffer=buf_u8,
            offset=max(0, off),
            strides=arr.strides,
        )
        if not arr.flags.writeable:
            out_v.flags.writeable = False
        return out_v
    except Exception:
        if fail_on_unpreservable:
            return _CAST_FAILED
        return arr.copy()
