"""Validate cache metadata, assembly logs and variant identities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .values import (
    _fmt_int_safe,
    _fmt_val_safe,
    _norm_arch_exact,
    _strict_nonneg_int,
)


def _parse_json_no_dup_keys(text: str) -> Any:
    """Strict JSON loader rejecting duplicate keys in any object."""
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_no_dup_pairs)


def _parse_triton_meta_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly parse genuine Triton compiler metadata JSON — counts ONLY value-validated fingerprint fields!"""
    try:
        raw = _parse_json_no_dup_keys(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return None, f"malformed JSON {path.name}: {exc}"
    if not isinstance(raw, dict):
        return None, None

    raw_names_found: list[str] = []
    errs: list[str] = []
    for nk_key in ("kernel_name", "kernel", "name"):
        if nk_key in raw and raw[nk_key] is not None:
            nv = raw[nk_key]
            if not isinstance(nv, str) or not nv.strip():
                errs.append(f"invalid {nk_key}={nv!r} in {path.name}")
            else:
                raw_names_found.append(nv.strip())
    if len(set(raw_names_found)) > 1:
        errs.append(f"contradictory kernel names {raw_names_found!r} in {path.name}")
    raw_name: str | None = raw_names_found[0] if (len(set(raw_names_found)) == 1) else None
    name_valid = isinstance(raw_name, str) and bool(raw_name.strip()) and not any(
        e.startswith(("invalid kernel", "invalid name", "contradictory kernel names")) for e in errs
    )

    def _bounded_int(key: str, *, min_val: int = 0, max_val: int | None = None) -> tuple[int | None, str | None]:
        if key not in raw or raw[key] is None:
            return None, None
        v = raw[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < min_val or (max_val is not None and v > max_val):
            return None, f"invalid {key}={v!r} in {path.name}"
        return int(v), None

    num_warps, e1 = _bounded_int("num_warps", min_val=1)
    num_stages, e2 = _bounded_int("num_stages", min_val=1)
    shared, e3 = _resolve_nonneg_int_aliases(raw, "compiled_shared_bytes", "shared", f"{path.name} shared bytes")
    n_regs, e4 = _resolve_nonneg_int_aliases(raw, "compiled_regs", "n_regs", f"{path.name} registers")
    if n_regs is not None and (n_regs < 1 or n_regs > 255):
        e4 = f"invalid n_regs={n_regs!r} in {path.name}"
        n_regs = None
    n_spills, e5 = _resolve_nonneg_int_aliases(raw, "triton_n_spills", "n_spills", f"{path.name} spill count")
    for e in (e1, e2, e3, e4, e5):
        if e:
            errs.append(e)

    # Strictly validate ALL target/arch & hash aliases against shared nested rules before normalization
    target = raw.get("target")
    target_backend: str | None = None
    if isinstance(target, dict):
        tb_raw = target.get("backend")
        if "backend" in target and tb_raw is not None:
            if isinstance(tb_raw, str) and tb_raw.strip():
                target_backend = tb_raw.strip()
            else:
                errs.append(f"invalid target.backend={tb_raw!r} in {path.name}")
    parsed_arches, arch_err = _extract_nested_arch_values(raw, path.name)
    if arch_err:
        errs.append(arch_err)
    target_arch: str | None = parsed_arches[0] if (arch_err is None and parsed_arches) else None
    target_valid = bool((arch_err is None) and (target_arch is not None or target_backend is not None))

    hash_vals_found: list[str] = []
    hash_err = False
    for nh_key in ("compilation_hash", "hash"):
        if nh_key in raw and raw[nh_key] is not None:
            hv = raw[nh_key]
            if not isinstance(hv, str) or not hv.strip():
                errs.append(f"invalid {nh_key}={hv!r} in {path.name}")
                hash_err = True
            else:
                hash_vals_found.append(hv.strip())
    if len(set(hash_vals_found)) > 1:
        errs.append(f"contradictory compilation_hash {hash_vals_found!r} in {path.name}")
        hash_err = True
    hash_val: str | None = hash_vals_found[0] if (not hash_err and len(set(hash_vals_found)) == 1) else None
    hash_valid = isinstance(hash_val, str) and len(hash_val) >= 4

    cdims = raw.get("cluster_dims")
    cdims_valid = (
        isinstance(cdims, list)
        and len(cdims) == 3
        and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in cdims)
    )

    valid_core_fields = {
        k
        for k, present in (
            ("num_warps", num_warps is not None),
            ("num_stages", num_stages is not None),
            ("shared", shared is not None),
            ("n_regs", n_regs is not None),
            ("n_spills", n_spills is not None),
            ("target", target_valid),
            ("hash", hash_valid),
            ("cluster_dims", cdims_valid),
        )
        if present
    }
    _triton_indicator_keys = {
        "num_warps", "num_stages", "n_regs", "compiled_regs",
        "n_spills", "triton_n_spills", "shared", "compiled_shared_bytes",
    }
    # Require >=2 VALUE-VALIDATED Triton fields AND at least one core compiler field (never accepting null target / bool hash!)
    if len(valid_core_fields) < 2 or not ({"num_warps", "num_stages", "n_regs", "n_spills", "target"} & valid_core_fields):
        # If there were explicit errors on Triton compiler fields (or contradictory aliases alongside any Triton indicator), report parse error;
        # unrelated project JSON files (e.g. package.json / config.json) are cleanly ignored!
        if errs and (_triton_indicator_keys & set(raw.keys())):
            return None, "; ".join(errs)
        return None, None
    if errs:
        return None, "; ".join(errs)
    # Never silently ignore a Triton compile metadata JSON (with >=2 validated core fields) just because `name` is missing/empty!
    if not name_valid:
        return None, (
            f"Triton metadata JSON {path.name} carries compiler metrics ({', '.join(sorted(valid_core_fields))}) "
            f"without valid kernel 'name' (n_spills={n_spills!r})"
        )

    assert isinstance(raw_name, str)
    return (
        {
            "kernel_name": raw_name.strip(),
            "json_path": str(path),
            "compilation_hash": hash_val if hash_valid else None,
            "target_backend": target_backend,
            "arch": target_arch,
            "num_warps": num_warps,
            "num_stages": num_stages,
            "compiled_shared_bytes": shared,
            "compiled_regs": n_regs,
            "triton_n_spills": n_spills,
        },
        None,
    )


def _is_within_root(path: Path, root_resolved: Path) -> bool:
    try:
        if path.is_symlink():
            return False
        path.resolve().relative_to(root_resolved)
        return True
    except Exception:
        return False


def _artifact_stem(path: Path) -> str:
    """Normalize artifact stem stripping compound suffixes like `.ptxas.log` / `.ptxas.txt`."""
    name = path.name
    low = name.lower()
    for suf in (".ptxas.log", ".ptxas.txt", ".json", ".ptx", ".sass", ".asm", ".cubin", ".py", ".log", ".txt"):
        if low.endswith(suf) and len(name) > len(suf):
            return name[: -len(suf)]
    return path.stem


def _format_variant_id(rdir: str, arch_tag: str, kname: str, seq_idx: int) -> str:
    vid = f"{rdir}/{kname}" if rdir else kname
    if arch_tag:
        vid = f"{vid}@{arch_tag}"
    if seq_idx > 0:
        vid = f"{vid}#dup{seq_idx}"
    return vid


def _normalize_ptxas_kernel_entry(pk: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize and validate a `ptxas` kernel entry supporting both `ptx_perf.parse_ptxas_log` keys and aliases."""
    if not isinstance(pk, dict):
        return None, "ptxas kernel entry is not a dict"
    nm_a = pk.get("kernel")
    nm_b = pk.get("kernel_name")
    if nm_a is not None and not isinstance(nm_a, str):
        return None, f"invalid ptxas kernel name {_fmt_val_safe(nm_a)}"
    if nm_b is not None and not isinstance(nm_b, str):
        return None, f"invalid ptxas kernel_name {_fmt_val_safe(nm_b)}"
    nm_a_s = nm_a.strip() if isinstance(nm_a, str) and nm_a.strip() else None
    nm_b_s = nm_b.strip() if isinstance(nm_b, str) and nm_b.strip() else None
    if nm_a_s and nm_b_s and nm_a_s != nm_b_s:
        return None, f"contradictory ptxas kernel names ({nm_a_s!r} vs {nm_b_s!r})"
    kname = nm_a_s or nm_b_s
    if not kname:
        return None, "ptxas kernel entry missing valid kernel identity"

    hash_a = pk.get("compilation_hash")
    hash_b = pk.get("hash")
    for hv in (hash_a, hash_b):
        if hv is not None and (not isinstance(hv, str) or not hv.strip()):
            return None, f"invalid ptxas compilation_hash {_fmt_val_safe(hv)}"
    hash_a_s = hash_a.strip() if isinstance(hash_a, str) and hash_a.strip() else None
    hash_b_s = hash_b.strip() if isinstance(hash_b, str) and hash_b.strip() else None
    if hash_a_s and hash_b_s and hash_a_s != hash_b_s:
        return None, f"contradictory ptxas compilation_hash ({hash_a_s!r} vs {hash_b_s!r})"
    comp_hash = hash_a_s or hash_b_s

    arch_a = pk.get("target_arch")
    arch_b = pk.get("arch")
    for av in (arch_a, arch_b):
        if av is not None and not isinstance(av, str):
            return None, f"invalid ptxas arch {_fmt_val_safe(av)}"
    arch_a_s = arch_a.strip() if isinstance(arch_a, str) and arch_a.strip() else None
    arch_b_s = arch_b.strip() if isinstance(arch_b, str) and arch_b.strip() else None
    if arch_a_s and arch_b_s and _norm_arch_exact(arch_a_s) != _norm_arch_exact(arch_b_s):
        return None, f"contradictory ptxas arch ({arch_a_s!r} vs {arch_b_s!r})"
    arch = arch_a_s or arch_b_s

    def _pair_int(k1: str, k2: str, *, min_v: int = 0, max_v: int | None = None) -> tuple[int | None, str | None]:
        has1 = k1 in pk
        has2 = k2 in pk
        v1 = pk.get(k1)
        v2 = pk.get(k2)
        if has1 and has2 and ((v1 is None) != (v2 is None)):
            return None, f"contradictory ptxas {k1}={_fmt_val_safe(v1)} vs {k2}={_fmt_val_safe(v2)}"
        parsed: list[int] = []
        for k_nm, raw_v in ((k1, v1), (k2, v2)):
            if raw_v is None:
                continue
            iv = _strict_nonneg_int(raw_v)
            if iv is None or iv < min_v or (max_v is not None and iv > max_v):
                return None, f"invalid ptxas {k_nm}={_fmt_val_safe(raw_v)}"
            parsed.append(iv)
        if len(parsed) == 2 and parsed[0] != parsed[1]:
            return None, f"contradictory ptxas {k1}={_fmt_int_safe(parsed[0])} vs {k2}={_fmt_int_safe(parsed[1])}"
        return (parsed[0] if parsed else None), None

    regs, e_r = _pair_int("registers", "registers_used", min_v=1, max_v=255)
    if e_r:
        return None, e_r
    st_b, e_st = _pair_int("spill_store_bytes", "spill_stores_bytes", min_v=0)
    if e_st:
        return None, e_st
    ld_b, e_ld = _pair_int("spill_load_bytes", "spill_loads_bytes", min_v=0)
    if e_ld:
        return None, e_ld

    # Reject contradictory explicit `has_register_spill` & preserve round-tripped `explicit_has_register_spill`
    raw_hrs = pk.get("has_register_spill")
    if raw_hrs is not None and not isinstance(raw_hrs, bool):
        return None, f"invalid ptxas has_register_spill={_fmt_val_safe(raw_hrs)}"
    raw_exp_hrs = pk.get("explicit_has_register_spill")
    if raw_exp_hrs is not None and not isinstance(raw_exp_hrs, bool):
        return None, f"invalid ptxas explicit_has_register_spill={_fmt_val_safe(raw_exp_hrs)}"
    if raw_hrs is not None and raw_exp_hrs is not None and raw_hrs != raw_exp_hrs:
        return None, f"contradictory ptxas has_register_spill={raw_hrs} vs explicit_has_register_spill={raw_exp_hrs}"
    hrs = raw_hrs if raw_hrs is not None else raw_exp_hrs
    any_pos = (st_b is not None and st_b > 0) or (ld_b is not None and ld_b > 0)
    both_zero = (st_b == 0 and ld_b == 0)
    if hrs is False and any_pos:
        return None, f"contradictory ptxas has_register_spill=False with spill bytes ({_fmt_val_safe(st_b)}, {_fmt_val_safe(ld_b)})"
    if hrs is True and both_zero:
        return None, "contradictory ptxas has_register_spill=True with 0 spill store/load bytes"

    return (
        {
            "kernel_name": kname,
            "arch": arch,
            "compilation_hash": comp_hash,
            "registers": regs,
            "spill_store_bytes": st_b,
            "spill_load_bytes": ld_b,
            "has_register_spill": True if (any_pos or hrs is True) else (False if both_zero else None),
            "explicit_has_register_spill": hrs,
        },
        None,
    )


def _resolve_nonneg_int_aliases(
    d: dict[str, Any],
    key_a: str,
    key_b: str,
    label: str,
) -> tuple[int | None, str | None]:
    """Validate alias pair strictly: rejects type errors, None-vs-int contradictions, and distinct values."""
    has_a = key_a in d
    has_b = key_b in d
    va_raw = d.get(key_a)
    vb_raw = d.get(key_b)
    if has_a and has_b and ((va_raw is None) != (vb_raw is None)):
        return None, f"contradictory {label} aliases ({key_a}={_fmt_val_safe(va_raw)} vs {key_b}={_fmt_val_safe(vb_raw)})"
    vals: list[int] = []
    for kn, rv in ((key_a, va_raw), (key_b, vb_raw)):
        if rv is None:
            continue
        iv = _strict_nonneg_int(rv)
        if iv is None:
            return None, f"invalid {label} {kn}={_fmt_val_safe(rv)}"
        vals.append(iv)
    if len(vals) == 2 and vals[0] != vals[1]:
        return None, f"contradictory {label} ({key_a}={_fmt_int_safe(vals[0])} vs {key_b}={_fmt_int_safe(vals[1])})"
    return (vals[0] if vals else None), None


def _extract_nested_arch_values(nested: dict[str, Any], src_label: str) -> tuple[list[str], str | None]:
    """Extract & validate all arch indicators from `arch`, `target_arch`, AND native Triton `target`."""
    arches: list[str] = []
    for na_key in ("arch", "target_arch"):
        if na_key in nested and nested[na_key] is not None:
            av = nested[na_key]
            if not isinstance(av, str) or not av.strip():
                return [], f"invalid nested {src_label}.{na_key}={_fmt_val_safe(av)}"
            arches.append(av.strip())
    if "target" in nested and nested["target"] is not None:
        tv = nested["target"]
        if isinstance(tv, str):
            if tv.strip():
                arches.append(tv.strip())
            else:
                return [], f"invalid empty nested {src_label}.target"
        elif isinstance(tv, dict):
            tb = tv.get("backend")
            tb_s = tb.strip().lower() if isinstance(tb, str) else ""
            if "arch" in tv and tv["arch"] is not None:
                ta = tv["arch"]
                if isinstance(ta, int) and not isinstance(ta, bool) and ta > 0:
                    arches.append(f"sm_{ta}" if tb_s in ("cuda", "") else str(ta))
                elif isinstance(ta, str) and ta.strip():
                    arches.append(ta.strip())
                else:
                    return [], f"invalid nested {src_label}.target.arch={_fmt_val_safe(ta)}"
        else:
            return [], f"invalid nested {src_label}.target={_fmt_val_safe(tv)}"
    if len({_norm_arch_exact(a) for a in arches}) > 1:
        return [], f"contradictory nested {src_label} arch ({arches!r})"
    return arches, None
