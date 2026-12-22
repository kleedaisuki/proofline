"""Public integration APIs grouped by frontend, calibration and output format."""

from proofline.evidence.inductor_gap import analyze_inductor_gap, parse_inductor_code
from proofline.evidence.triton_lint import lint_triton_kernel
from proofline.graph.onnx import analyze_onnx_file, inspect_onnx_file
from proofline.presentation.launch import emit_launch_configs
from proofline.presentation.profiles import (
    format_profile_submission,
    get_validation_scorecard,
)

__all__ = [
    "analyze_inductor_gap",
    "parse_inductor_code",
    "lint_triton_kernel",
    "analyze_onnx_file",
    "inspect_onnx_file",
    "emit_launch_configs",
    "format_profile_submission",
    "get_validation_scorecard",
]
