"""Public report APIs; renderers share only document and numeric codecs."""

from proofline.presentation._numbers import _safe_tflops
from proofline.presentation.blueprint import render_blueprint_html_report
from proofline.presentation.cluster import render_cluster_html_report
from proofline.presentation.comparison import diff_reports
from proofline.presentation.hardware_charts import (
    _build_bank_conflict_grid,
    _build_occupancy_cliff_series,
)
from proofline.presentation.markdown import (
    _format_gate_pair_consistent,
    format_diff_markdown,
)
from proofline.presentation.optimize import render_optimize_html_report
from proofline.presentation.roofline import _extract_roofline_points, render_html_report

__all__ = [
    "diff_reports",
    "format_diff_markdown",
    "render_html_report",
    "render_optimize_html_report",
    "render_cluster_html_report",
    "render_blueprint_html_report",
    "_safe_tflops",
    "_build_bank_conflict_grid",
    "_build_occupancy_cliff_series",
    "_format_gate_pair_consistent",
    "_extract_roofline_points",
]
