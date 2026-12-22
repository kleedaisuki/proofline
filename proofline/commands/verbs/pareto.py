"""Proofline pareto command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.application import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import (
    _materialize_fx_cli_inputs,
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_nonempty_str,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
    _parse_cli_seed_arg,
)

# User-visible option, domain field, help. The solver owns shape defaults.
DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    ("--m", "m", "GEMM/MLP rows M"),
    ("--n", "n", "GEMM/MLP output cols N"),
    ("--k", "k", "GEMM/MLP reduction dim K"),
    ("--batch", "batch", "Batch size"),
    ("--heads", "num_q_heads", "Attention query heads"),
    ("--kv-heads", "num_kv_heads", "Attention KV heads"),
    ("--q-len", "q_len", "Attention query length"),
    ("--kv-len", "kv_len", "Attention KV length"),
    ("--head-dim", "head_dim", "Attention head dim"),
    ("--rows", "num_rows", "Reduction/norm/softmax rows"),
    ("--hidden", "hidden_dim", "Reduction/norm/softmax/MoE hidden dim"),
    ("--c-in", "c_in", "Conv2d input channels"),
    ("--c-out", "c_out", "Conv2d output channels"),
    ("--h", "h", "Conv2d height"),
    ("--w", "w", "Conv2d width"),
    ("--kernel-size", "kernel_size", "Conv2d kernel size"),
    ("--experts", "num_experts", "MoE total experts"),
    ("--tokens", "total_tokens", "MoE total tokens"),
    ("--top-k-experts", "top_k_experts", "MoE active top-k experts"),
    ("--ffn", "ffn_dim", "MoE FFN hidden dim"),
)

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.discovery.accuracy_pareto import PARETO_OP_FAMILIES

    p: CommandParser = CommandParser(
        section="pareto",
        prog="proofline pareto",
        description=(
            "Zero-GPU Error-Bounded Precision & Approximation Pareto optimizer: "
            "single-operator Pareto frontier with overflow/conditioning cliff gating ('op') "
            "or whole-model per-layer mixed-precision MCKP ('module')."
        ),
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="pareto_action", required=True)

    p_op: CommandParser = sub.add_parser(
        "op", help="Compute Error-Speedup Pareto frontier for a single operator family", allow_abbrev=False
    )
    p_op.add_argument("family", choices=PARETO_OP_FAMILIES, help="Operator family")
    p_op.add_argument("--gpu", setting="gpu", help="Single GPU preset or profile .json")
    for flag, parameter, hint in DIMENSIONS:
        p_op.add_argument(flag, dest=parameter, type=_parse_cli_pos_int, help=hint)
    p_op.add_argument("--causal", action=argparse.BooleanOptionalAction, help="Apply a causal attention mask")
    p_op.add_argument(
        "--use-cuda-graph", action=argparse.BooleanOptionalAction, help="Model CUDA Graph launch costs"
    )
    p_op.add_argument(
        "--input-bound", type=_parse_cli_pos_float, setting="input_bound", help="Peak input magnitude bound"
    )
    p_op.add_argument(
        "--outlier-ratio",
        type=_parse_cli_ge1_float,
        setting="outlier_ratio",
        help="Peak-to-RMS activation outlier ratio",
    )
    p_op.add_argument(
        "--condition-number",
        type=_parse_cli_ge1_float,
        setting="condition_number",
        help="Operator condition number",
    )
    p_op.add_argument(
        "--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget"
    )
    p_op.add_argument(
        "--min-sqnr-db",
        type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0),
        default=None,
        help="Target minimum SQNR in dB",
    )
    p_op.add_argument(
        "--error-mode", choices=("typical_rms", "worst_case", "empirical_rms"), setting="error_mode"
    )
    p_op.add_argument(
        "--verify-cpu",
        action=argparse.BooleanOptionalAction,
        help="Run CPU reference fake-quantization simulation",
    )
    p_op.add_argument(
        "--sparsity-calibrated",
        action=argparse.BooleanOptionalAction,
        help="Assume 2:4 sparse weights are calibrated",
    )
    p_op.add_argument("--sparse", action=argparse.BooleanOptionalAction, help="Include 2:4 sparsity recipes")
    p_op.add_argument(
        "--low-rank", action=argparse.BooleanOptionalAction, help="Include low-rank SVD recipes"
    )
    p_op.add_argument(
        "--winograd", action=argparse.BooleanOptionalAction, help="Include Winograd Conv2d recipes"
    )
    p_op.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    p_op.add_argument("--json", action="store_true")

    p_mod: CommandParser = sub.add_parser(
        "module",
        help="Solve whole-model per-layer mixed-precision MCKP on a PyTorch nn.Module",
        allow_abbrev=False,
    )
    p_mod.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:Class(k=v)'")
    p_mod.add_argument(
        "--input",
        required=True,
        type=_parse_cli_nonempty_str,
        help="Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'",
    )
    p_mod.add_argument("--gpu", setting="gpu", help="Single GPU preset or profile .json")
    p_mod.add_argument(
        "--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget"
    )
    p_mod.add_argument(
        "--min-sqnr-db",
        type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0),
        default=None,
        help="Target minimum SQNR in dB",
    )
    p_mod.add_argument(
        "--verify-cpu",
        action=argparse.BooleanOptionalAction,
        help="Run end-to-end CPU mixed-precision verification",
    )
    p_mod.add_argument(
        "--auto-tighten", action=argparse.BooleanOptionalAction, help="Tighten layers on coupling overshoot"
    )
    p_mod.add_argument(
        "--cast-cost",
        action=argparse.BooleanOptionalAction,
        help="Include inter-layer cast boundary traffic cost",
    )
    p_mod.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    p_mod.add_argument("--json", action="store_true")

    return p.parse_args(argv)


def _cmd_pareto(argv: list[str]) -> None:
    """Error-bounded precision & approximation Pareto optimizer (`proofline pareto <op|module>`)."""
    a: argparse.Namespace = _parse_args(argv)
    from proofline.discovery.accuracy_pareto import (
        analyze_operator_pareto,
        format_pareto_report,
        solve_mixed_precision_pareto,
    )

    gpu_o: GPU = _parse_single_gpu_spec(a.gpu, command=f"pareto {a.pareto_action}")

    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if a.pareto_action == "op":
            shape_kw: dict[str, Any] = {
                name: dim for _, name, _ in DIMENSIONS if (dim := getattr(a, name)) is not None
            }
            for name in ("causal", "use_cuda_graph"):
                if getattr(a, name) is not None:
                    shape_kw[name] = getattr(a, name)
            rep: dict[str, Any] = analyze_operator_pareto(
                a.family,
                gpu_o,
                input_bound=a.input_bound,
                outlier_ratio=a.outlier_ratio,
                condition_number=a.condition_number,
                max_rel_error=a.max_rel_error,
                min_sqnr_db=a.min_sqnr_db,
                error_mode=a.error_mode,
                verify_cpu=a.verify_cpu,
                sparsity_calibrated=a.sparsity_calibrated,
                include_sparse=a.sparse,
                include_low_rank=a.low_rank,
                include_winograd=a.winograd,
                seed=a.seed,
                **shape_kw,
            )
        else:
            from proofline.commands.models import _instantiate_model

            _lbl, mod = _instantiate_model(a.target, meta_init=False)
            ex_in: Any = _materialize_fx_cli_inputs(str(a.input))
            rep = solve_mixed_precision_pareto(
                mod,
                ex_in,
                gpu_o,
                max_rel_error=a.max_rel_error,
                min_sqnr_db=a.min_sqnr_db,
                verify_end_to_end_cpu=a.verify_cpu,
                auto_tighten=a.auto_tighten,
                include_cast_boundary_cost=a.cast_cost,
                seed=a.seed,
            )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_pareto_report(rep))
