"""Compiler evidence from ptxas logs; preserve partial records and device provenance."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from proofline.evidence.ptx_policy import allowed_architectures, preferred_device
from proofline.hardware.arch_specs import compute_sm_occupancy
from proofline.hardware.devices import GPU, GPU_PRESETS


def _canon_ptx_arch(arch_str: str | None) -> str | None:
    if not arch_str or not str(arch_str).strip():
        return None
    raw = str(arch_str).strip().lower()
    m = re.fullmatch(r"sm_?(\d+[a-z]?)", raw)
    if m:
        return f"sm_{m.group(1)}"
    return raw


_PTXAS_KERNEL_RE = re.compile(r"Compiling entry function\s+'([^']+)'(?:\s+for\s+'([^']+)')?")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")
_PTXAS_SPILL_ST_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores")
_PTXAS_SPILL_LD_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame")


def _resolve_device_for_arch(arch_str: str | None) -> tuple[GPU | None, bool, bool]:
    """Resolve a GPU preset matching `arch_str` (preserving `sm_90a` vs `sm_90` suffix).

    Returns `(device_or_none, arch_known, has_arch_specific_a_suffix)`.
    """
    if not arch_str or not str(arch_str).strip():
        return None, False, False
    raw = str(arch_str).strip().lower()
    # Direct preset match first
    for k in GPU_PRESETS:
        if k.lower() == raw:
            return GPU_PRESETS[k], True, raw.endswith("a")
    norm = raw.replace("_", "")
    has_a = norm.endswith("a") and norm in allowed_architectures()
    base = norm[:-1] if has_a else norm
    preset: str | None = preferred_device(norm)
    if preset is not None and preset in GPU_PRESETS:
        return GPU_PRESETS[preset], True, has_a
    for g in GPU_PRESETS.values():
        if g.arch.lower() == base:
            return g, True, has_a
    return None, False, has_a


_PTXAS_FN_PROP_RE = re.compile(r"Function properties for\s+([^\s:]+)")


def parse_ptxas_log(
    log_text_or_path: str | Path,
    *,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Parse `ptxas --verbose` output into strictly nullable COMPILED/PARTIAL/UNPARSED/UNAVAILABLE records.

    Never fills missing metrics with `0` or `False`, and never upgrades occupancy to `COMPILED`
    (occupancy requires launch parameters `threads_per_cta` and `dynamic_smem_bytes` -> `DERIVED`
    when both are explicitly supplied, or `ESTIMATED` / `UNAVAILABLE` otherwise).
    """
    if isinstance(log_text_or_path, Path) or (
        isinstance(log_text_or_path, str) and "\n" not in log_text_or_path and os.path.exists(log_text_or_path)
    ):
        text = Path(log_text_or_path).read_text(encoding="utf-8", errors="replace")
    else:
        text = str(log_text_or_path)

    if not text.strip():
        return {
            "status": "unavailable",
            "evidence": "UNAVAILABLE",
            "n_kernels": 0,
            "any_spill": None,
            "kernels": [],
        }

    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_helper_fn_props = False

    def _finalize(entry: dict[str, Any]) -> None:
        regs = entry["registers"]
        smem_b = entry["smem_bytes"]
        spill_st = entry["spill_store_bytes"]
        spill_ld = entry["spill_load_bytes"]
        if entry.get("spill_store_seen_pos"):
            spill_st = max(spill_st or 0, 1) if (spill_st is None or spill_st == 0) else spill_st
        if entry.get("spill_load_seen_pos"):
            spill_ld = max(spill_ld or 0, 1) if (spill_ld is None or spill_ld == 0) else spill_ld
        # Both spill stores AND spill loads must be present to prove 0-spill (Fixes R2 P1 #5!)
        both_spill_known = spill_st is not None and spill_ld is not None
        any_positive_spill = (spill_st is not None and spill_st > 0) or (spill_ld is not None and spill_ld > 0)
        has_contradiction = bool(
            entry.get("has_spill_contradiction")
            or entry.get("has_reg_contradiction")
            or entry.get("has_smem_contradiction")
            or entry.get("has_stack_contradiction")
        )
        if any_positive_spill:
            entry["has_register_spill"] = True
        elif has_contradiction:
            entry["has_register_spill"] = None
        elif both_spill_known:
            entry["has_register_spill"] = False
        else:
            entry["has_register_spill"] = None
        entry["spill_reported"] = both_spill_known or any_positive_spill

        # Resolve device strictly from log's own target_arch if present, else caller device
        log_dev, log_arch_known, _ = _resolve_device_for_arch(entry.get("target_arch"))
        occ_dev = log_dev if log_arch_known else device

        missing_occ_params: list[str] = []
        if threads_per_cta is None:
            missing_occ_params.append("threads_per_cta")
        if dynamic_smem_bytes is None:
            missing_occ_params.append("dynamic_smem_bytes")
        if smem_b is None:
            missing_occ_params.append("compiled_static_smem_bytes")
        if occ_dev is None:
            missing_occ_params.append("target_device")
        if regs is None:
            missing_occ_params.append("compiled_registers")

        if regs is not None and regs > 0 and occ_dev is not None and threads_per_cta is not None and not entry.get("has_reg_contradiction") and not entry.get("has_smem_contradiction"):
            tot_smem_b = float((smem_b or 0) + (dynamic_smem_bytes or 0))
            occ = compute_sm_occupancy(int(regs), int(threads_per_cta), tot_smem_b, occ_dev)
            entry["occupancy_pct"] = occ["occupancy_pct"]
            entry["resident_ctas_per_sm"] = occ["resident_ctas_per_sm"]
            entry["occupancy_limiter"] = occ["limiting_resource"]
            entry["next_reg_cliff_down"] = occ["next_reg_cliff_down"]
            entry["occupancy_evidence"] = "DERIVED" if (dynamic_smem_bytes is not None and smem_b is not None) else "ESTIMATED"
            entry["occupancy_missing_params"] = missing_occ_params
        else:
            entry["occupancy_pct"] = None
            entry["resident_ctas_per_sm"] = None
            entry["occupancy_limiter"] = None
            entry["next_reg_cliff_down"] = None
            entry["occupancy_evidence"] = "UNAVAILABLE"
            entry["occupancy_missing_params"] = missing_occ_params

        if regs is not None and both_spill_known and not has_contradiction:
            entry["parse_completeness"] = "complete"
            entry["evidence"] = "COMPILED"
        elif regs is not None or entry["spill_reported"] or smem_b is not None or has_contradiction:
            entry["parse_completeness"] = "partial"
            entry["evidence"] = "PARTIAL"
        else:
            entry["parse_completeness"] = "header_only"
            entry["evidence"] = "PARTIAL"
        entry.pop("spill_store_seen_pos", None)
        entry.pop("spill_load_seen_pos", None)
        kernels.append(entry)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        mk = _PTXAS_KERNEL_RE.search(line)
        if mk:
            if cur is not None:
                _finalize(cur)
            in_helper_fn_props = False
            cur = {
                "kernel": mk.group(1),
                "target_arch": mk.group(2),
                "registers": None,
                "smem_bytes": None,
                "stack_bytes": None,
                "spill_store_bytes": None,
                "spill_load_bytes": None,
                "spill_store_seen_pos": False,
                "spill_load_seen_pos": False,
                "has_spill_contradiction": False,
                "has_reg_contradiction": False,
                "has_smem_contradiction": False,
                "has_stack_contradiction": False,
            }
            continue
        # Track `Function properties for <name>` so helper-function spills NEVER overwrite entry kernel! (Fixes R2 P1 #4!)
        mfp = _PTXAS_FN_PROP_RE.search(line)
        if mfp and cur is not None:
            fn_nm = mfp.group(1).strip("'\"")
            in_helper_fn_props = bool(cur["kernel"] is not None and fn_nm != cur["kernel"])
            continue
        if cur is None and (("Used " in line and "registers" in line) or "spill stores" in line):
            in_helper_fn_props = False
            cur = {
                "kernel": None,
                "target_arch": None,
                "registers": None,
                "smem_bytes": None,
                "stack_bytes": None,
                "spill_store_bytes": None,
                "spill_load_bytes": None,
                "spill_store_seen_pos": False,
                "spill_load_seen_pos": False,
                "has_spill_contradiction": False,
                "has_reg_contradiction": False,
                "has_smem_contradiction": False,
                "has_stack_contradiction": False,
            }
        if cur is None:
            continue
        # Fail closed: inside any helper `Function properties for <other>` block, NEVER parse
        # registers, smem, stack, or spill lines into the enclosing entry kernel! (Fixes R4 P1 #3!)
        if in_helper_fn_props:
            continue
        mr = _PTXAS_REGS_RE.search(line)
        if mr:
            rv_reg = int(mr.group(1))
            if cur["registers"] is not None and cur["registers"] != rv_reg:
                cur["has_reg_contradiction"] = True
            else:
                cur["registers"] = rv_reg
        ms = _PTXAS_SMEM_RE.search(line)
        if ms:
            sv_sm = int(ms.group(1))
            if cur["smem_bytes"] is not None and cur["smem_bytes"] != sv_sm:
                cur["has_smem_contradiction"] = True
                cur["smem_bytes"] = max(cur["smem_bytes"], sv_sm)
            else:
                cur["smem_bytes"] = sv_sm
        mst = _PTXAS_STACK_RE.search(line)
        if mst:
            sv_stk = int(mst.group(1))
            if cur["stack_bytes"] is not None and cur["stack_bytes"] != sv_stk:
                cur["has_stack_contradiction"] = True
                cur["stack_bytes"] = max(cur["stack_bytes"], sv_stk)
            else:
                cur["stack_bytes"] = sv_stk
        msp_s = _PTXAS_SPILL_ST_RE.search(line)
        if msp_s:
            sv_st = int(msp_s.group(1))
            if sv_st > 0:
                cur["spill_store_seen_pos"] = True
            if cur["spill_store_bytes"] is None:
                cur["spill_store_bytes"] = sv_st
            elif sv_st != cur["spill_store_bytes"]:
                cur["has_spill_contradiction"] = True
                cur["spill_store_bytes"] = max(cur["spill_store_bytes"], sv_st)
        msp_l = _PTXAS_SPILL_LD_RE.search(line)
        if msp_l:
            sv_ld = int(msp_l.group(1))
            if sv_ld > 0:
                cur["spill_load_seen_pos"] = True
            if cur["spill_load_bytes"] is None:
                cur["spill_load_bytes"] = sv_ld
            elif sv_ld != cur["spill_load_bytes"]:
                cur["has_spill_contradiction"] = True
                cur["spill_load_bytes"] = max(cur["spill_load_bytes"], sv_ld)

    if cur is not None:
        _finalize(cur)

    if not kernels:
        return {
            "status": "unparsed",
            "evidence": "UNPARSED",
            "n_kernels": 0,
            "any_spill": None,
            "kernels": [],
        }

    parse_errors_top: list[str] = []
    for ke in kernels:
        if ke.get("has_spill_contradiction"):
            parse_errors_top.append(f"contradictory spill line values inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_reg_contradiction"):
            parse_errors_top.append(f"contradictory register counts inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_smem_contradiction"):
            parse_errors_top.append(f"contradictory smem bytes inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
        if ke.get("has_stack_contradiction"):
            parse_errors_top.append(f"contradictory stack frame bytes inside ptxas entry {ke.get('kernel') or '<unnamed>'}")
    all_complete = all(k["evidence"] == "COMPILED" for k in kernels) and not parse_errors_top
    any_complete = any(k["evidence"] == "COMPILED" for k in kernels)
    top_ev = "COMPILED" if all_complete else ("PARTIAL" if any_complete or kernels else "UNPARSED")
    # Never emit any_spill=False on partial/contradictory logs (consistent with _validate_preparsed_ptxas!)
    if any(k["has_register_spill"] is True for k in kernels):
        any_spill: bool | None = True
    elif all_complete and all(k["has_register_spill"] is False for k in kernels):
        any_spill = False
    else:
        any_spill = None

    rep_out: dict[str, Any] = {
        "status": "ok" if all_complete else "partial",
        "evidence": top_ev,
        "threads_per_cta": threads_per_cta,
        "dynamic_smem_bytes": dynamic_smem_bytes,
        "n_kernels": len(kernels),
        "any_spill": any_spill,
        "kernels": kernels,
    }
    if parse_errors_top:
        rep_out["parse_errors"] = parse_errors_top
    return rep_out
