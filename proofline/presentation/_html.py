"""Shared HTML document, escaping, and optional field accessors."""

from __future__ import annotations

import html
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from proofline.presentation._numbers import _format_safe_int, _sanitize_html_json


@lru_cache(maxsize=None)
def _asset(name: str) -> str:
    """Fetch shipped sources once, then inline them into every standalone report."""
    return (
        files("proofline.presentation")
        .joinpath("assets")
        .joinpath(name)
        .read_text(encoding="utf-8")
    )


def _render_html_doc(
    rep_title: str,
    subtitle_html: str,
    body_sections_html: str,
    *,
    chart: str | None = None,
    data: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
    strict_out_path: bool = False,
) -> str:
    css: str = _asset("base.css")
    script: str = ""
    if chart is not None:
        css += _asset(f"{chart}.css")
        # Serialize once for every chart. Python repr embeds invalid JS booleans,
        # and a '<' in an untrusted label must not end the inline script.
        encoded: str = json.dumps(
            _sanitize_html_json(data), ensure_ascii=False, allow_nan=False
        ).replace("<", "\\u003c")
        script = f"<script>\nconst DATA = {encoded};\n{_asset('svg.js')}{_asset(f'{chart}.js')}</script>\n"
    doc = (
        f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n'
        f'<meta name="viewport" content="width=device-width,initial-scale=1" />\n'
        f"<title>{_esc(rep_title)}</title>\n<style>\n{css}\n</style>\n</head>\n<body>\n"
        f'<div class="wrap">\n  <header>\n    <h1>{_esc(rep_title)}</h1>\n'
        f'    <div class="sub">{subtitle_html}</div>\n  </header>\n{body_sections_html}\n</div>\n'
        f"{script}</body>\n</html>\n"
    )
    if out_path is not None:
        if strict_out_path and isinstance(out_path, str) and not out_path.strip():
            raise ValueError("out_path must be a non-empty file path")
        p = Path(out_path)
        if strict_out_path and p.exists() and p.is_dir():
            raise ValueError(f"out_path points to an existing directory: {out_path!r}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc, encoding="utf-8", newline="\n")
    return doc


def _kpi_cards_html(
    kpis: list[tuple[str, Any]], *, k_cls: str = "kpi-k", v_cls: str = "kpi-v"
) -> str:
    return "".join(
        f'<div class="kpi"><div class="{k_cls}">{_esc(k)}</div><div class="{v_cls}">{_esc(v)}</div></div>'
        for k, v in kpis
    )


def _esc(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return html.escape(_format_safe_int(val), quote=True)
    if isinstance(val, (dict, list, tuple)):
        return html.escape(str(_sanitize_html_json(val)), quote=True)
    return html.escape(str(val), quote=True)


def _first_present(payload: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in payload:
            v = payload.get(k)
            if v is not None and v != "":
                return v
    return None


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _as_list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else (list(v) if isinstance(v, tuple) else [])


def _resolve_raw_metric_val(d: dict[str, Any], key: str) -> Any:
    """Authoritative `{key}_raw` lookup for HTML Roofline/KPI consistency with `diff_reports`."""
    rk = f"{key}_raw"
    if rk in d:
        return d[rk]
    return d.get(key)


def _badge_cls(val: str) -> str:
    u = str(val).upper()
    if u in ("MEASURED", "CONFIRMED", "FASTER", "PASS", "OK"):
        return "b-ok"
    if u in ("COMPILED", "DERIVED", "STATIC"):
        return "b-info"
    if u in ("ESTIMATED", "WARN", "INCONCLUSIVE_NOISE", "MEASURED_UNVERIFIED_PARITY"):
        return "b-warn"
    if u in (
        "REFUTED",
        "PARITY_FAILED",
        "MEASURED_PARITY_FAILED",
        "REGRESSION_EXCEEDED",
        "SLOWER",
        "INFEASIBLE",
        "FAIL",
    ):
        return "b-bad"
    return "b-muted"
