"""Read repeated and wide Nsight Compute CSV tables."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from .aggregation import aggregate_counters
from .counter_validation import (
    LaunchId,
    _canonical_launch_id_key,
)
from .metrics import (
    _PCT_EXPLICIT_UNITS,
    _RATIO_EXPLICIT_UNITS,
    _REGS_VALID_UNITS,
    _SCALED_COUNT_UNITS,
    _STALL_CPI_VALID_UNITS,
    _apply_ncu_slot,
    _classify_ncu_metric_name,
    _convert_bytes_to_kib,
    _convert_scaled_count,
    _convert_time_to_us,
    _finalize_ncu_kernel,
    _mark_ncu_slot_invalid,
)
from .policy import Vocabulary
from .values import (
    _load_text_source,
    _parse_number_strict,
    _sanitize_json,
)

_NCU_COMPANION_COLS = frozenset(
    {
        "id",
        "process id",
        "process name",
        "host name",
        "device",
        "context",
        "stream",
        "block size",
        "grid size",
        "metric name",
        "metric value",
        "metric unit",
        "section name",
        "duration",
    }
)


_NCU_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?$")


def _is_ncu_header_row(row: list[str]) -> bool:
    cols = [c.lstrip("\ufeff").strip().lower() for c in row]
    if "kernel name" not in cols or len(cols) < 2:
        return False
    # Genuine NCU CSV headers never contain numeric data cells (including thousands-separated `"1,000"`; kills R11 P1-01 & R12 P1-01!)
    if any(_parse_number_strict(c)[0] is not None for c in cols if c):
        return False
    other = [c for c in cols if c != "kernel name"]
    is_explicit_long = ("metric name" in cols) and ("metric value" in cols)
    if (not is_explicit_long) and any(
        c in ("n/a", "na", "none", "null", "nan", "inf", "-inf", "+inf", "us", "ns", "ms", "s", "%", "byte", "kbyte", "mbyte", "gbyte", "ratio", "clock", "cycle", "warp", "sector", "request", "instruction")
        for c in cols
    ):
        return False
    return any((c in _NCU_COMPANION_COLS) or (_classify_ncu_metric_name(c) is not None) for c in other)


def _has_malformed_csv_quotes(text: str) -> str | None:
    """Detect truncated unclosed trailing quotes and stray unescaped quotes in CSV text."""
    in_quotes = False
    at_field_start = True
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if in_quotes:
            if ch == '"':
                if idx + 1 < n and text[idx + 1] == '"':
                    idx += 2
                    continue
                in_quotes = False
                at_field_start = False
                # After closing quote, next char (if any) must be delimiter or newline
                if idx + 1 < n and text[idx + 1] not in (",", "\r", "\n"):
                    return "unexpected character after closing CSV quote"
        else:
            if ch == '"':
                if not at_field_start:
                    return "unexpected quote inside unquoted CSV field"
                in_quotes = True
                at_field_start = False
            elif ch in (",", "\r", "\n"):
                at_field_start = True
            else:
                at_field_start = False
        idx += 1
    if in_quotes:
        return "unclosed trailing quote in truncated CSV input"
    return None


def _strip_concatenated_csv_boms(text: str) -> str:
    """Strip UTF-8 BOMs at segment line boundaries outside quoted CSV fields so repeated BOM headers parse cleanly."""
    if "\ufeff" not in text:
        return text
    out: list[str] = []
    in_quotes = False
    at_field_start = True
    at_line_start = True
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if not in_quotes and at_line_start and ch == "\ufeff":
            idx += 1
            continue
        if in_quotes:
            if ch == '"':
                if idx + 1 < n and text[idx + 1] == '"':
                    out.append('""')
                    idx += 2
                    continue
                in_quotes = False
                at_field_start = False
            at_line_start = False
            out.append(ch)
        else:
            if ch == '"' and at_field_start:
                in_quotes = True
                at_field_start = False
                at_line_start = False
            elif ch in ("\r", "\n"):
                at_field_start = True
                at_line_start = True
            elif ch == ",":
                at_field_start = True
                at_line_start = False
            else:
                at_field_start = False
                at_line_start = False
            out.append(ch)
        idx += 1
    return "".join(out)


def parse_ncu_csv(csv_source: str | Path) -> dict[str, Any]:
    """Parse Nsight Compute (`ncu --csv` details OR `--page raw`) CSV output into MEASURED kernel metrics."""
    vocabulary: Vocabulary = Vocabulary.active()
    text, src_path = _load_text_source(csv_source, "NCU CSV")
    text = _strip_concatenated_csv_boms(text.lstrip("\ufeff"))
    def _ncu_error_return(msg: str) -> dict[str, Any]:
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "format": None,
                "n_kernels": 0,
                "n_kernels_parsed": 0,
                "n_kernels_discovered": 0,
                "identity_ambiguous": False,
                "identity_ambiguous_kernels": [],
                "identity_ambiguous_segments": [],
                "kernels": [],
                "aggregate": None,
                "warnings": [msg],
            }
        )

    if not text.strip():
        return _ncu_error_return("Empty Nsight Compute CSV input.")

    # Parse full CSV BEFORE filtering `==PROF==` rows so multiline quoted CSV fields stay intact!
    quote_err = _has_malformed_csv_quotes(text)
    if quote_err is not None:
        return _ncu_error_return(f"CSV parse error: {quote_err}")
    try:
        raw_csv_rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as exc:
        return _ncu_error_return(f"CSV parse error: {exc}")
    parsed_rows = [
        r
        for r in raw_csv_rows
        if any(c.strip() for c in r) and not (len(r) == 1 and r[0].lstrip().startswith("=="))
    ]
    first_hdr_idx = next((i for i, r in enumerate(parsed_rows) if _is_ncu_header_row(r)), None)
    if first_hdr_idx is None:
        return _ncu_error_return("No valid Nsight Compute CSV header containing 'Kernel Name' + companion columns found.")

    warnings: list[str] = []
    formats_seen: set[str] = set()
    long_records: dict[tuple[Any, ...], dict[str, Any]] = {}
    long_id_records: dict[tuple[int, LaunchId], dict[tuple[Any, ...], dict[str, Any]]] = {}
    ordered_recs: list[dict[str, Any]] = []
    wide_id_records: dict[tuple[int, LaunchId], list[dict[str, Any]]] = {}
    launch_seq = 0
    report_segment = 0
    header_count = 0
    ambiguous_seg_kernels: set[tuple[int, str]] = set()
    dup_id_warnings: list[str] = []
    unnamed_launch_rows = 0
    unnamed_launch_keys: set[tuple[Any, ...]] = set()

    i = first_hdr_idx
    header: list[str] = []
    header_low: list[str] = []
    is_long = False
    col_slots: list[tuple[int, str, str, str]] = []
    col_map: dict[str, int | None] = {}

    def _setup_header(row: list[str], next_row: list[str] | None) -> int:
        nonlocal header, header_low, is_long, col_slots, col_map, report_segment, header_count
        header_count += 1
        if header_count > 1:
            report_segment += 1
            warnings.append(
                f"Repeated NCU CSV header detected (segment {report_segment}); isolating launch IDs per header segment."
            )
        header = [c.lstrip("\ufeff").strip() for c in row]
        header_low = [c.lower() for c in header]

        # Reject duplicate structural identity / details columns instead of silently picking column 0
        structural_cols = (
            "id",
            "kernel name",
            "metric name",
            "metric value",
            "metric unit",
            "section name",
            "process id",
            "host name",
            "device",
            "context",
            "stream",
            "block size",
            "grid size",
        )
        dup_struct = [sc for sc in structural_cols if header_low.count(sc) > 1]
        if dup_struct:
            raise ValueError(f"Duplicate structural column(s) in NCU CSV header: {', '.join(dup_struct)}")

        def _idx(name: str) -> int | None:
            return header_low.index(name) if name in header_low else None

        col_map = {
            "id": _idx("id"),
            "kernel_name": _idx("kernel name"),
            "metric_name": _idx("metric name"),
            "metric_value": _idx("metric value"),
            "metric_unit": _idx("metric unit"),
            "section_name": _idx("section name"),
            "process_id": _idx("process id"),
            "host_name": _idx("host name"),
            "device": _idx("device"),
            "context": _idx("context"),
            "stream": _idx("stream"),
            "block_size": _idx("block size"),
            "grid_size": _idx("grid size"),
        }
        is_long = (
            col_map["kernel_name"] is not None
            and col_map["metric_name"] is not None
            and col_map["metric_value"] is not None
        )
        formats_seen.add("details_long" if is_long else "raw_wide")
        if is_long:
            col_slots = []
            return 1

        units_row = [""] * len(header)
        advance = 1
        mapped_header_slots = [
            (j, vocabulary.classify(hname))
            for j, hname in enumerate(header)
        ]
        mapped_header_slots = [(j, sl) for j, sl in mapped_header_slots if sl is not None]

        def _is_recognized_ncu_unit_token(slot: str, cell_raw: str) -> bool:
            u = cell_raw.strip()
            if not u:
                return False
            # Explicit NCU dimensionless unit `"1"` is valid ONLY for dimensionless scalar/register/ratio slots
            if u == "1" and (
                slot == "registers_per_thread"
                or slot in _SCALED_COUNT_UNITS
                or slot
                in (
                    "achieved_occupancy_pct",
                    "theoretical_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                )
                or slot.startswith("stall_pct:")
            ):
                return True
            if _parse_number_strict(u)[0] is not None:
                return False
            if slot == "duration":
                return _convert_time_to_us(Fraction(1), u, False)[0] is not None
            if slot in ("smem_requested", "smem_allocated", "smem_static", "smem_dynamic"):
                return _convert_bytes_to_kib(Fraction(1), u, False)[0] is not None
            if slot == "registers_per_thread":
                return u in _REGS_VALID_UNITS
            if slot in _SCALED_COUNT_UNITS:
                return _convert_scaled_count(Fraction(1), u, False, slot)[0] is not None
            if slot.startswith("stall_cpi:"):
                return u in _STALL_CPI_VALID_UNITS
            if (
                slot in (
                    "achieved_occupancy_pct",
                    "theoretical_occupancy_pct",
                    "l1_hit_rate_pct",
                    "l2_hit_rate_pct",
                    "gmem_load_efficiency_pct",
                    "compute_throughput_pct",
                    "dram_throughput_pct",
                    "memory_subsystem_throughput_pct",
                )
                or slot.startswith("stall_pct:")
            ):
                return u in (_PCT_EXPLICIT_UNITS | _RATIO_EXPLICIT_UNITS)
            return False

        if next_row is not None and not _is_ncu_header_row(next_row):
            ck = col_map["kernel_name"]
            cid = col_map["id"]
            nk = next_row[ck].strip() if (ck is not None and ck < len(next_row)) else ""
            nid = next_row[cid].strip() if (cid is not None and cid < len(next_row)) else ""
            # NCU units rows NEVER carry a launch ID value (such as `-0` or negative/hex IDs; kills R15 P1-02!)
            if nk == "" and nid == "":
                if len(next_row) > len(header):
                    raise ValueError(
                        f"Malformed NCU CSV units row with {len(next_row)} columns exceeding header width {len(header)}."
                    )
                def _is_unit_like_token(slot: str, cell_raw: str) -> bool:
                    if _is_recognized_ncu_unit_token(slot, cell_raw):
                        return True
                    u = cell_raw.strip()
                    if not u or u == "1" or len(u) > 64:
                        return False
                    if _parse_number_strict(u)[0] is not None:
                        return False
                    if u.lower() in ("nan", "inf", "-inf", "+inf", "n/a", "na", "none", "null", "true", "false"):
                        return False
                    return any(ch.isalpha() or ch in "%/" for ch in u)

                def _is_missing_unit_placeholder(tok: str) -> bool:
                    return tok.strip().lower() in ("", "n/a", "na", "none", "null", "-")

                # Positively verify wide units rows across mapped + unmapped metric columns, retaining explicit incompatible units (e.g. `bytes` on `%`; kills R19 P0-02!).
                mapped_idx_set = {idx_m for idx_m, _ in mapped_header_slots}
                id_cols_blank = (
                    (ck is None or ck >= len(next_row) or not next_row[ck].strip())
                    and (cid is None or cid >= len(next_row) or not next_row[cid].strip())
                )
                has_non_num_unit = any(
                    idx_m < len(next_row)
                    and _is_unit_like_token(sl_m, next_row[idx_m])
                    and _parse_number_strict(next_row[idx_m])[0] is None
                    for idx_m, sl_m in mapped_header_slots
                )
                has_numeric_mapped = any(
                    idx_m < len(next_row)
                    and not _is_recognized_ncu_unit_token(sl_m, next_row[idx_m])
                    and not (has_non_num_unit and next_row[idx_m].strip() == "1")
                    and _parse_number_strict(next_row[idx_m])[0] is not None
                    for idx_m, sl_m in mapped_header_slots
                )
                has_numeric_unmapped = any(
                    j not in (ck, cid)
                    and j not in mapped_idx_set
                    and j < len(next_row)
                    and next_row[j].strip() not in ("", "1")
                    and _parse_number_strict(next_row[j])[0] is not None
                    for j in range(len(header))
                )
                has_unit_like = any(
                    idx_m < len(next_row) and _is_unit_like_token(sl_m, next_row[idx_m])
                    for idx_m, sl_m in mapped_header_slots
                )
                all_cells_unit_like = bool(
                    mapped_header_slots
                    and all(
                        idx_m < len(next_row)
                        and (
                            not next_row[idx_m].strip()
                            or _is_unit_like_token(sl_m, next_row[idx_m])
                            or (has_non_num_unit and next_row[idx_m].strip() == "1")
                            or (has_unit_like and id_cols_blank and _is_missing_unit_placeholder(next_row[idx_m]))
                        )
                        for idx_m, sl_m in mapped_header_slots
                    )
                )
                all_cells_recognized_units = bool(
                    mapped_header_slots
                    and all(
                        idx_m < len(next_row)
                        and (
                            not next_row[idx_m].strip()
                            or _is_recognized_ncu_unit_token(sl_m, next_row[idx_m])
                            or (id_cols_blank and _is_missing_unit_placeholder(next_row[idx_m]))
                        )
                        for idx_m, sl_m in mapped_header_slots
                    )
                )
                if (not has_numeric_mapped) and (not has_numeric_unmapped) and has_unit_like and all_cells_unit_like and (has_non_num_unit or all_cells_recognized_units):
                    units_row = [
                        ("" if _is_missing_unit_placeholder(next_row[j]) else next_row[j].strip()) if j < len(next_row) else ""
                        for j in range(len(header))
                    ]
                    advance = 2
        col_slots = []
        for idx_c, hname in enumerate(header):
            slot = vocabulary.classify(hname)
            if slot is not None:
                col_slots.append((idx_c, slot, units_row[idx_c] if idx_c < len(units_row) else "", hname))
        return advance

    def _cell(row: list[str], key: str) -> str | None:
        ci = col_map.get(key)
        if ci is None or ci >= len(row):
            return None
        v = row[ci].strip()
        return v if v else None

    ambiguous_long_ids: set[tuple[int, LaunchId]] = set()
    ambiguous_wide_ids: set[tuple[int, LaunchId]] = set()
    unnamed_long_ids: set[tuple[int, LaunchId]] = set()
    seen_by_launch: defaultdict[tuple[object, ...], set[tuple[str, str]]] = defaultdict(set)
    while i < len(parsed_rows):
        row = parsed_rows[i]
        if _is_ncu_header_row(row):
            nxt = parsed_rows[i + 1] if i + 1 < len(parsed_rows) else None
            try:
                i += _setup_header(row, nxt)
            except ValueError as exc:
                return _ncu_error_return(str(exc))
            continue

        if header and len(row) > len(header):
            # Extra CSV columns (e.g. unquoted comma in numeric values like `1,234`) shift downstream fields; fail closed
            return _ncu_error_return(
                f"Malformed NCU CSV data row with {len(row)} columns exceeding header width {len(header)} (possible unquoted comma or delimiter shift)."
            )

        kname = _cell(row, "kernel_name")
        if not kname:
            # Non-empty structural data row missing Kernel Name MUST NOT be silently dropped
            has_struct_data = bool(
                _cell(row, "id") is not None
                or _cell(row, "metric_name") is not None
                or _cell(row, "metric_value") is not None
                or any(_parse_number_strict(c)[0] is not None for c in row if c.strip())
            )
            if has_struct_data:
                unnamed_launch_rows += 1
                u_id = _cell(row, "id")
                # In raw-wide format every row is a distinct kernel launch (never merge two unnamed wide rows sharing an ID; kills R13 P2-01!).
                if is_long and u_id is not None:
                    lid_canon_u = _canonical_launch_id_key(u_id)
                    lid_key_u = (report_segment, lid_canon_u)
                    u_key: tuple[Any, ...] = (report_segment, "id", lid_canon_u)
                    unnamed_long_ids.add(lid_key_u)
                    if lid_key_u in long_id_records:
                        if lid_key_u not in ambiguous_long_ids:
                            ambiguous_long_ids.add(lid_key_u)
                            for prev_lu in long_id_records[lid_key_u].values():
                                prev_lu["_identity_ambiguous"] = True
                                if prev_lu.get("kernel_name"):
                                    ambiguous_seg_kernels.add((report_segment, str(prev_lu.get("kernel_name") or "")))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {u_id!r} (including unnamed row) within segment {report_segment}; launch identity ambiguous."
                        )
                else:
                    u_key = (report_segment, "row", i)
                    if not is_long and u_id is not None:
                        wid_canon_u = _canonical_launch_id_key(u_id)
                        wid_key_u = (report_segment, wid_canon_u)
                        prev_wu = wide_id_records.setdefault(wid_key_u, [])
                        if prev_wu:
                            if wid_key_u not in ambiguous_wide_ids:
                                ambiguous_wide_ids.add(wid_key_u)
                                for pr_wu in prev_wu:
                                    pr_wu["_identity_ambiguous"] = True
                                    if pr_wu.get("kernel_name"):
                                        ambiguous_seg_kernels.add((report_segment, str(pr_wu.get("kernel_name") or "")))
                            dup_id_warnings.append(
                                f"Duplicate NCU raw-wide launch ID {u_id!r} (including unnamed row) within segment {report_segment}; launch identity ambiguous."
                            )
                        else:
                            prev_wu.append({"_identity_ambiguous": True, "kernel_name": ""})
                unnamed_launch_keys.add(u_key)
            i += 1
            continue

        if is_long:
            kid = _cell(row, "id")
            if kid is None:
                ambiguous_seg_kernels.add((report_segment, kname))
            pid = _cell(row, "process_id")
            host_id = _cell(row, "host_name")
            dev_id = _cell(row, "device")
            ctx_id = _cell(row, "context")
            str_id = _cell(row, "stream")
            blk = _cell(row, "block_size")
            grd = _cell(row, "grid_size")
            # Include report_segment, host_name & canonical launch ID key so `-0` vs `0` unify across hosts/parsers/validators
            kid_canon = _canonical_launch_id_key(kid) if kid is not None else None
            comp_key = (report_segment, kid_canon, host_id or "", pid or "", dev_id or "", ctx_id or "", str_id or "", kname, blk or "", grd or "")
            rec = long_records.get(comp_key)
            if rec is None:
                rec = {
                    "id": kid,
                    "report_segment": report_segment,
                    "launch_seq": launch_seq,
                    "kernel_name": kname,
                    "host_name": host_id,
                    "process_id": pid,
                    "device_id": dev_id,
                    "context_id": ctx_id,
                    "stream_id": str_id,
                    "block_size": blk,
                    "grid_size": grd,
                    "_identity_ambiguous": kid is None,
                    "_long_missing_id": kid is None,
                }
                launch_seq += 1
                long_records[comp_key] = rec
                ordered_recs.append(rec)
                # Track `(report_segment, canonical_id)` across distinct kernels/configs AND unnamed details-long rows
                if kid_canon is not None:
                    lid_key = (report_segment, kid_canon)
                    bucket = long_id_records.setdefault(lid_key, {})
                    if lid_key in unnamed_long_ids:
                        rec["_identity_ambiguous"] = True
                        ambiguous_seg_kernels.add((report_segment, kname))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {kid!r} (sharing ID with unnamed row) within segment {report_segment}; launch identity ambiguous."
                        )
                    if bucket and comp_key not in bucket:
                        if lid_key not in ambiguous_long_ids:
                            ambiguous_long_ids.add(lid_key)
                            for prev_r in bucket.values():
                                prev_r["_identity_ambiguous"] = True
                                ambiguous_seg_kernels.add((report_segment, str(prev_r.get("kernel_name") or "")))
                        rec["_identity_ambiguous"] = True
                        ambiguous_seg_kernels.add((report_segment, kname))
                        dup_id_warnings.append(
                            f"Duplicate NCU details-long launch ID {kid!r} across distinct kernels/configs in segment {report_segment}; launch identity ambiguous."
                        )
                    bucket[comp_key] = rec
            mname = _cell(row, "metric_name") or ""
            mval_raw = _cell(row, "metric_value")
            munit = _cell(row, "metric_unit") or ""
            sec_name = (_cell(row, "section_name") or "").strip().lower()
            # Flag repeated identical metric names within the same `(segment, id, section)` launch as duplicate-launch ambiguity,
            # while allowing cross-Section display of the same launch metric (still value-checked by `_store_slot`; kills R12 P2-02!).
            mname_key = mname.strip().lower()
            if mname_key:
                seen_mnames: set[tuple[str, str]] = seen_by_launch[comp_key]
                dedup_mkey: tuple[str, str] = (sec_name, mname_key)
                if dedup_mkey in seen_mnames:
                    rec["_identity_ambiguous"] = True
                    ambiguous_seg_kernels.add((report_segment, kname))
                    dup_id_warnings.append(
                        f"Duplicate metric {mname!r} for launch ID {kid!r} of {kname!r} in segment {report_segment}; launch identity ambiguous."
                    )
                else:
                    seen_mnames.add(dedup_mkey)
            slot = vocabulary.classify(mname)
            mval, had_pct = _parse_number_strict(mval_raw)
            if mval is not None:
                if slot is not None:
                    _apply_ncu_slot(rec, slot, mval, munit, had_pct, mname, warnings)
            elif slot is not None:
                inv_key = "duration_us" if slot == "duration" else slot
                _mark_ncu_slot_invalid(rec, inv_key)
                raw_disp = mval_raw if (mval_raw is not None and mval_raw.strip()) else "<empty>"
                warnings.append(f"invalid or missing numeric value {raw_disp!r} for NCU metric {mname!r} ({inv_key})")
        else:
            wide_id = _cell(row, "id")
            wide_missing_id = bool(col_map["id"] is not None and wide_id is None)
            rec = {
                "id": wide_id,
                "report_segment": report_segment,
                "launch_seq": launch_seq,
                "kernel_name": kname,
                "host_name": _cell(row, "host_name"),
                "process_id": _cell(row, "process_id"),
                "device_id": _cell(row, "device"),
                "context_id": _cell(row, "context"),
                "stream_id": _cell(row, "stream"),
                "block_size": _cell(row, "block_size"),
                "grid_size": _cell(row, "grid_size"),
                "_identity_ambiguous": wide_missing_id,
            }
            if wide_missing_id:
                ambiguous_seg_kernels.add((report_segment, kname))
            if wide_id is not None:
                wid_canon = _canonical_launch_id_key(wide_id)
                wid_key = (report_segment, wid_canon)
                prev_wide = wide_id_records.setdefault(wid_key, [])
                if prev_wide:
                    if wid_key not in ambiguous_wide_ids:
                        ambiguous_wide_ids.add(wid_key)
                        for pr_w in prev_wide:
                            pr_w["_identity_ambiguous"] = True
                            pr_kn = str(pr_w.get("kernel_name") or "").strip()
                            if pr_kn:
                                ambiguous_seg_kernels.add((report_segment, pr_kn))
                    rec["_identity_ambiguous"] = True
                    ambiguous_seg_kernels.add((report_segment, kname))
                    dup_id_warnings.append(
                        f"Duplicate NCU raw-wide launch ID {wide_id!r} within segment {report_segment}; launch identity ambiguous."
                    )
                else:
                    prev_wide.append(rec)
            launch_seq += 1
            for ci, slot, unit, hname in col_slots:
                if ci >= len(row):
                    inv_key = "duration_us" if slot == "duration" else slot
                    _mark_ncu_slot_invalid(rec, inv_key)
                    warnings.append(f"truncated row missing column for NCU metric {hname!r} ({inv_key})")
                    continue
                cell_raw = row[ci]
                mval, had_pct = _parse_number_strict(cell_raw)
                if mval is not None:
                    _apply_ncu_slot(rec, slot, mval, unit, had_pct, hname, warnings)
                else:
                    inv_key = "duration_us" if slot == "duration" else slot
                    _mark_ncu_slot_invalid(rec, inv_key)
                    raw_disp = cell_raw.strip() if (cell_raw is not None and cell_raw.strip()) else "<empty>"
                    warnings.append(f"invalid or empty numeric value {raw_disp!r} for NCU metric {hname!r} ({inv_key})")
            ordered_recs.append(rec)
        i += 1

    # Propagate per-(segment, kernel_name) missing/duplicate-ID ambiguity ONLY to launches of that kernel in that segment
    for r in ordered_recs:
        if (r.get("report_segment", 0), str(r.get("kernel_name") or "")) in ambiguous_seg_kernels:
            r["_identity_ambiguous"] = True
    identity_ambiguous = bool(ambiguous_seg_kernels)
    if dup_id_warnings:
        warnings.extend(list(dict.fromkeys(dup_id_warnings))[:8])
    elif identity_ambiguous:
        warnings.append(
            "NCU details CSV lacked an 'ID' value for kernel(s): "
            + ", ".join(sorted({kn for _, kn in ambiguous_seg_kernels})[:8])
            + "; distinct launches of those kernel(s) may have merged."
        )

    if unnamed_launch_keys:
        warnings.append(
            f"NCU CSV contained {unnamed_launch_rows} non-empty data row(s) across {len(unnamed_launch_keys)} "
            "launch(es) with missing Kernel Name; discovered launch & duration coverage marked incomplete."
        )

    finalized = [_finalize_ncu_kernel(r, warnings) for r in ordered_recs]
    n_discovered = len(finalized) + len(unnamed_launch_keys)
    all_pub_kernels = [p for p, _ in finalized]
    parsed_pairs = [(pub, raw) for pub, raw in finalized if pub["n_parsed_metrics"] > 0]
    fmt_label = "+".join(sorted(formats_seen)) if formats_seen else None
    if not parsed_pairs:
        return _sanitize_json(
            {
                "status": "parse_error",
                "evidence": "UNPARSED",
                "source_path": src_path,
                "format": fmt_label,
                "n_kernels": len(all_pub_kernels),
                "n_kernels_parsed": 0,
                "n_kernels_discovered": n_discovered,
                "identity_ambiguous": identity_ambiguous,
                "identity_ambiguous_kernels": sorted({kn for _, kn in ambiguous_seg_kernels}),
                "identity_ambiguous_segments": [
                    {"report_segment": seg, "kernel_name": kn}
                    for seg, kn in sorted(ambiguous_seg_kernels)
                ],
                "kernels": all_pub_kernels,
                "aggregate": None,
                "warnings": list(dict.fromkeys(warnings or ["Found kernel rows, but 0 valid Nsight Compute metric counters parsed."])),
            }
        )

    aggregate: dict[str, Any] = aggregate_counters(
        [r for _, r in parsed_pairs],
        n_discovered=n_discovered,
        identity_ambiguous=identity_ambiguous,
        has_long_missing_id=any(bool(r.get("_long_missing_id")) for r in ordered_recs),
        warnings=warnings,
    )

    return _sanitize_json(
        {
            "status": "ok",
            "evidence": "MEASURED",
            "source_path": src_path,
            "format": fmt_label,
            "n_kernels": len(all_pub_kernels),
            "n_kernels_parsed": len(parsed_pairs),
            "n_kernels_discovered": n_discovered,
            "identity_ambiguous": identity_ambiguous,
            "identity_ambiguous_kernels": sorted({kn for _, kn in ambiguous_seg_kernels}),
            "identity_ambiguous_segments": [
                {"report_segment": seg, "kernel_name": kn}
                for seg, kn in sorted(ambiguous_seg_kernels)
            ],
            "kernels": all_pub_kernels,
            "aggregate": aggregate,
            "warnings": list(dict.fromkeys(warnings)),
        }
    )
