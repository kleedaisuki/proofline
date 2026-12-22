"""Proofline forge command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.application import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import (
    _materialize_fx_cli_inputs,
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_int_bounds,
    _parse_cli_nonempty_raw_str,
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_float,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
    _parse_cli_regs_int,
)

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="forge",
        prog="proofline forge",
        description="Launch-aware executable kernel synthesizer & closed-loop refinement engine (Triton / CUDA + launch optimization).",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="forge_action", required=True)

    p_l: CommandParser = sub.add_parser(
        "launch",
        help="Compare 6 launch/dispatch regimes (eager Triton, C++ AOT, CUDA Graph, PDL, grouped, megakernel)",
        allow_abbrev=False,
    )
    p_l.add_argument(
        "--exec-us", type=_parse_cli_nonneg_float, required=True, help="Per-kernel execution floor in microseconds"
    )
    p_l.add_argument("--gpu", setting="gpu")
    p_l.add_argument("--kernels", type=_parse_cli_pos_int, setting="kernels", help="Number of kernels in chain/batch")
    p_l.add_argument("--dynamic-shapes", action="store_true")
    p_l.add_argument("--host-sync", action="store_true")
    p_l.add_argument(
        "--grouped", action="store_true", help="Homogeneous batch launches eligible for grouped single-launch"
    )
    p_l.add_argument("--megakernel", action="store_true", help="Eligible for persistent megakernel fusion")
    p_l.add_argument("--smem-kb", type=_parse_cli_nonneg_float, default=None)
    p_l.add_argument("--regs", type=lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=512), default=None)
    p_l.add_argument("--json", action="store_true")

    p_s: CommandParser = sub.add_parser(
        "scaffold",
        help="Synthesize AST-verified Triton/CUDA kernel scaffold with solved tiles + launch wrapper",
        allow_abbrev=False,
    )
    p_s.add_argument("family", choices=("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"))
    p_s.add_argument("--gpu", setting="gpu")
    p_s.add_argument("--dtype", setting="dtype")
    p_s.add_argument("--backend", choices=("triton", "cuda"), setting="backend")
    p_s.add_argument("--no-launch-wrapper", action="store_true")
    p_s.add_argument("--dynamic-shapes", action="store_true")
    p_s.add_argument("--max-regs", type=_parse_cli_regs_int, setting="max_regs")
    p_s.add_argument("--m", type=_parse_cli_pos_int, setting="m")
    p_s.add_argument("--n", type=_parse_cli_pos_int, setting="n")
    p_s.add_argument("--k", type=_parse_cli_pos_int, setting="k")
    p_s.add_argument("--batch", type=_parse_cli_pos_int, setting="batch")
    p_s.add_argument("--heads", type=_parse_cli_pos_int, setting="heads")
    p_s.add_argument("--kv-heads", type=_parse_cli_pos_int, setting="kv_heads")
    p_s.add_argument("--q-len", type=_parse_cli_pos_int, setting="q_len")
    p_s.add_argument("--kv-len", type=_parse_cli_pos_int, setting="kv_len")
    p_s.add_argument("--head-dim", type=_parse_cli_pos_int, setting="head_dim")
    p_s.add_argument("--no-causal", action="store_true")
    p_s.add_argument(
        "--op-kind",
        choices=("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"),
        setting="op_kind",
    )
    p_s.add_argument("--rows", type=_parse_cli_pos_int, setting="rows")
    p_s.add_argument("--hidden", type=_parse_cli_pos_int, setting="hidden")
    p_s.add_argument("--steps", type=lambda v: _parse_cli_int_bounds(v, min_val=2, max_val=256), setting="steps")
    p_s.add_argument("--experts", type=_parse_cli_pos_int, setting="experts")
    p_s.add_argument("--tokens", type=_parse_cli_pos_int, setting="tokens")
    p_s.add_argument("--top-k-experts", type=_parse_cli_pos_int, setting="top_k_experts")
    p_s.add_argument("--ffn", type=_parse_cli_pos_int, setting="ffn")
    p_s.add_argument("--skew", type=_parse_cli_ge1_float, setting="skew")
    p_s.add_argument("--out", type=_parse_cli_nonempty_str, default=None, help="Write generated kernel code to file")
    p_s.add_argument("--json", action="store_true")

    p_i: CommandParser = sub.add_parser(
        "iterate",
        help="Closed-loop mutation step from PTX/ptxas/SASS/NCU/parity/bench + launch overhead",
        allow_abbrev=False,
    )
    p_i.add_argument("--floor-us", type=_parse_cli_pos_float, required=True)
    p_i.add_argument("--gpu", setting="gpu")
    p_i.add_argument("--measured-us", type=_parse_cli_pos_float, default=None)
    p_i.add_argument(
        "--launch-mode",
        choices=(
            "eager_triton_python",
            "eager_cpp_aot_launcher",
            "cuda_graph_capture",
            "pdl_cuda_graph_chain",
            "grouped_single_launch",
            "persistent_megakernel",
        ),
        setting="launch_mode",
    )
    p_i.add_argument("--kernels", type=_parse_cli_pos_int, setting="kernels")
    p_i.add_argument("--dynamic-shapes", action="store_true")
    p_i.add_argument("--grouped", action="store_true")
    p_i.add_argument("--megakernel", action="store_true")
    p_i.add_argument(
        "--target-eff", type=lambda v: _parse_cli_float_bounds(v, min_val=0.1, max_val=1.0), setting="target_eff"
    )
    p_i.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--error-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--bench-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--json", action="store_true")

    p_fx: CommandParser = sub.add_parser(
        "fx-codegen",
        help="Lower a PyTorch FX module into fused runnable Triton kernels with CPU parity",
        allow_abbrev=False,
    )
    p_fx.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:Class(k=v)'")
    p_fx.add_argument(
        "--input",
        required=True,
        type=_parse_cli_nonempty_str,
        help="Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'",
    )
    p_fx.add_argument("--gpu", setting="fx_gpu")
    p_fx.add_argument("--dtype", setting="dtype")
    p_fx.add_argument(
        "--max-rel-error",
        type=_parse_cli_pos_float,
        default=None,
        help="Optional relative error budget for automatic mixed-precision planning",
    )
    p_fx.add_argument(
        "--fuse-fp8-epilogue", action="store_true", help="Fuse blockwise FP8 quantization epilogue into GEMM kernels"
    )
    p_fx.add_argument("--no-verify-cpu", action="store_true", help="Skip CPU FP32 semantic parity verification")
    p_fx.add_argument(
        "--out", type=_parse_cli_nonempty_str, default=None, help="Write combined runnable Triton module to file"
    )
    p_fx.add_argument("--json", action="store_true")

    return p.parse_args(argv)


def _cmd_forge(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.compiler.kernel_forge import (
        forge_iterate,
        format_forge_report,
        plan_launch_strategy,
        synthesize_kernel_scaffold,
    )

    gpu_o: GPU = _parse_single_gpu_spec(a.gpu, command=f"forge {a.forge_action}")
    rep: dict[str, Any]
    if a.forge_action == "launch":
        rep = plan_launch_strategy(
            a.exec_us,
            gpu_o,
            num_kernels_in_chain=a.kernels,
            static_shapes=not a.dynamic_shapes,
            has_host_sync=a.host_sync,
            homogeneous_batch_launches=a.grouped,
            can_fuse_megakernel=a.megakernel,
            smem_union_kb=a.smem_kb,
            regs_union=a.regs,
        )
    elif a.forge_action == "scaffold":
        rep = synthesize_kernel_scaffold(
            a.family,
            gpu_o,
            dtype=a.dtype,
            backend=a.backend,
            include_launch_wrapper=not a.no_launch_wrapper,
            static_shapes=not a.dynamic_shapes,
            max_regs_per_thread=a.max_regs,
            m=a.m,
            n=a.n,
            k=a.k,
            batch=a.batch,
            num_q_heads=a.heads,
            num_kv_heads=a.kv_heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            causal=not a.no_causal,
            op_kind=a.op_kind,
            num_rows=a.rows,
            hidden_dim=a.hidden,
            recurrent_steps=a.steps,
            num_experts=a.experts,
            total_tokens=a.tokens,
            top_k_experts=a.top_k_experts,
            ffn_dim=a.ffn,
            skew_factor=a.skew,
        )
        if a.out:
            out_p: str = os.path.abspath(a.out)
            if os.path.isdir(out_p):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
            parent: str = os.path.dirname(out_p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(str(rep["code"]))
    elif a.forge_action == "fx-codegen":
        from proofline.commands.models import _instantiate_model
        from proofline.compiler.fx_triton_codegen import (
            format_fx_codegen_report,
            lower_fx_module_to_triton,
        )

        out_p_fx: str | None = None
        if a.out:
            out_p_fx = os.path.abspath(a.out)
            if os.path.isdir(out_p_fx):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            _lbl, mod = _instantiate_model(a.target, meta_init=False)
            ex_in: Any = _materialize_fx_cli_inputs(str(a.input))
            rep = lower_fx_module_to_triton(
                mod,
                ex_in,
                gpu_o,
                dtype=a.dtype,
                max_rel_error=a.max_rel_error,
                fuse_fp8_epilogue=bool(a.fuse_fp8_epilogue),
                verify_cpu=not a.no_verify_cpu,
            )
            if out_p_fx is not None:
                parent = os.path.dirname(out_p_fx)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(out_p_fx, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(str(rep.get("combined_code", rep.get("code", ""))))
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_fx_codegen_report(rep))
        return
    else:  # iterate

        def _load_json_dict(path_s: str | None, flag: str) -> dict[str, Any] | None:
            if not path_s:
                return None
            if not os.path.isfile(path_s):
                raise ValueError(f"{flag} file not found: {path_s!r}")
            try:
                with open(path_s, "r", encoding="utf-8") as fh:
                    obj: Any = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to load {flag} JSON {path_s!r}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{flag} JSON root must be an object")
            return obj

        rep = forge_iterate(
            a.floor_us,
            gpu_o,
            measured_us=a.measured_us,
            current_launch_mode=a.launch_mode,
            num_kernels_in_chain=a.kernels,
            static_shapes=not a.dynamic_shapes,
            homogeneous_batch_launches=a.grouped,
            can_fuse_megakernel=a.megakernel,
            target_efficiency=a.target_eff,
            ptx_source=a.ptx,
            ptxas_log=a.ptxas_log,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            error_report=_load_json_dict(a.error_json, "--error-json"),
            bench_report=_load_json_dict(a.bench_json, "--bench-json"),
        )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_forge_report(rep))
