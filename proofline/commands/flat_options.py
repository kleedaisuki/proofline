"""The historical flat syntax is a policy-aware adapter, not a second solver."""

from __future__ import annotations

import argparse
from typing import Any

from proofline.commands.models import _parse_parallel_strategy
from proofline.commands.options import CommandParser
from proofline.config import current_config, effective_settings


class _FlatParser(CommandParser):
    def defaults_for(self, namespace: object) -> dict[str, Any]:
        values: dict[str, Any] = super().defaults_for(namespace)
        if getattr(namespace, "advise_gguf", None):
            # The historical GGUF advisor takes its workload from serving,
            # while --llm uses the longer legacy generation benchmark.
            for key in ("prompt_len", "gen_len", "batch_size"):
                if not current_config().has_override("legacy", key):
                    values[key] = None
        return values


def parse_args(raw_argv: list[str]) -> argparse.Namespace:
    from proofline import __version__
    from proofline.commands.subcommands import KNOWN_SUBCOMMANDS

    p: _FlatParser = _FlatParser(
        section="legacy",
        epilog=(
            "Use --config PATH before or after a verb to apply a TOML or JSON overlay. "
            "proofline solve [PROGRAM.toml|PROGRAM.json] [--set NAME=VALUE] [--json]; "
            "proofline config show|validate [PATH] [--json]."
        ),
        description=(
            "Zero-GPU PyTorch, LLM, GGUF, and ONNX Roofline profiler & low-level GPU optimization planner. "
            + "Agents: run 'proofline skill', then 'proofline skill TOPIC' for one workflow. "
            + "Subcommands: "
            + " | ".join(sorted(KNOWN_SUBCOMMANDS))
        ),
    )
    p.add_argument("--version", action="version", version=f"proofline {__version__}")
    p.add_argument(
        "--model", nargs="+", default=None, help="one or more 'module:factory' or 'file.py:Class(k=v)' specs"
    )
    p.add_argument(
        "--input",
        default=None,
        help="shape or multi-tensor spec, e.g. '1,256,512', '1,512:long', or 'obs=1,40;act=1,24,6'",
    )
    p.add_argument("--gpu", setting="gpu", help="preset name (--list-gpus), bundled profile, or .json path")
    p.add_argument(
        "--dtype",
        help="Target format from the formats catalog",
        setting="dtype",
    )
    p.add_argument("--phase", choices=("forward", "train", "both", "decode", "prefill"), setting="phase")
    p.add_argument("--use", choices=("stage_fwd", "stage_train", "abs_floor", "eager"), setting="use")
    p.add_argument("--profile", default=None, help="calibrated profile json")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    p.add_argument(
        "--no-meta-init",
        action="store_true",
        help="instantiate --model on CPU instead of zero-RAM meta device",
    )
    p.add_argument("--list-gpus", action="store_true")
    p.add_argument("--formal-z3", action="store_true", help="run Z3 SMT lower-bound certificate check")
    p.add_argument(
        "--emit-lean", default=None, help="emit and check Lean 4 idealized-model lower-bound certificate file"
    )
    p.add_argument(
        "--symbolic", default=None, help="print SymPy symbolic bounds for op (gemm|sdpa|recurrent_wm)"
    )
    p.add_argument(
        "--precision-sweep",
        action="store_true",
        help="sweep FP32/TF32/BF16/FP8/INT8/INT4 and 2:4 sparsity bounds",
    )
    p.add_argument(
        "--rewrite-opt",
        action="store_true",
        help="run exact algebraic rewrite family (R_exact) Z3 optimization & prescriptions",
    )
    p.add_argument(
        "--compare-gpus",
        default=None,
        help="comma-separated list of GPU/TPU/Apple presets or profile .json paths to compare",
    )
    p.add_argument(
        "--microarch", action="store_true", help="include 5-wall microarchitecture breakdown and advice"
    )
    p.add_argument(
        "--kv-cache-gb",
        type=float,
        setting="kv_cache_gb",
        help="KV cache size in GiB for VRAM capacity / offload check",
    )
    p.add_argument(
        "--custom-ops",
        nargs="*",
        default=None,
        help="optional 'module_or_file.py[:setup_fn]' hooks registering custom CUDA/Triton op handlers",
    )
    p.add_argument(
        "--canonical",
        action="store_true",
        help="build optimal canonical ComputeDAG G* (zero/identity + CSE + assoc DP + sibling fusion) and report invariant floor",
    )
    p.add_argument(
        "--emit-canonical-lean",
        default=None,
        help="emit and verify implementation-invariant Lean 4 lower-bound certificate for canonical G* under the explicit roofline model",
    )
    p.add_argument(
        "--advise",
        action="store_true",
        help="emit ranked Computation-Graph Optimization Waterfall (saved us & concrete graph actions)",
    )
    p.add_argument(
        "--backward",
        action="store_true",
        help="include backward-pass & activation rematerialization recommendations with --advise",
    )
    p.add_argument(
        "--advise-gguf",
        default=None,
        help="inspect a .gguf model file directly (0 MB weight load) and print ranked graph & speculative optimizations",
    )
    p.add_argument(
        "--draft-gguf", default=None, help="optional speculative draft .gguf file for --advise-gguf"
    )
    p.add_argument(
        "--spec-tokens",
        type=int,
        setting="spec_tokens",
        help="speculative draft token count K_spec for --advise-gguf / --llm",
    )
    p.add_argument(
        "--llm",
        default=None,
        help="analytical LLM by model catalog name, @recipe, config.json or layers=...,d=...",
    )
    p.add_argument("--prompt-len", type=int, setting="prompt_len", help="prompt sequence length L0 for --llm")
    p.add_argument(
        "--gen-len", type=int, setting="gen_len", help="Output tokens for --llm; 0 models prefill only"
    )
    p.add_argument("--batch-size", type=int, setting="batch_size", help="batch size for --llm")
    p.add_argument("--quant", setting="quant", help="quantization format for --llm (bf16|fp8|w8a16|w4a16)")
    p.add_argument(
        "--llm-sweep", action="store_true", help="sweep BF16/W8A16/W4A16/FP8 quantization on --llm"
    )
    p.add_argument(
        "--moe-offload", action="store_true", help="evaluate tiered VRAM + Host-DDR5 MoE placement on --llm"
    )
    p.add_argument(
        "--host-ram-gb", type=float, setting="host_ram_gb", help="host RAM capacity in GiB for --moe-offload"
    )
    p.add_argument(
        "--host-bw-gbs",
        type=float,
        setting="host_bw_gbs",
        help="host DRAM bandwidth in GB/s for --moe-offload",
    )
    p.add_argument(
        "--recurrent-rollout",
        action="store_true",
        help="analyze weight-shared recurrent L2 residency, CUDAGraph gain, and free planning batch size B_free",
    )
    p.add_argument(
        "--from-trace",
        default=None,
        help="path to offline torch.profiler Chrome trace JSON for 4-bucket Measured-vs-Roofline attribution",
    )
    p.add_argument(
        "--profile-gap",
        action="store_true",
        help="run idle-gated live Eager vs CUDAGraph timing and decompose gap into 4 Roofline buckets",
    )
    p.add_argument(
        "--train-saturate",
        action="store_true",
        help="run full 6-stage training saturation planner (B_max, B_sat, remat test, AdamW fused, and multi-job P*)",
    )
    p.add_argument(
        "--grad-accum",
        type=int,
        setting="grad_accum",
        help="gradient accumulation steps for --train-saturate",
    )
    p.add_argument(
        "--fused-opt",
        action=argparse.BooleanOptionalAction,
        help="assume fused=True optimizer for --train-saturate",
    )
    p.add_argument(
        "--lock-batch",
        action=argparse.BooleanOptionalAction,
        help="treat input batch_size as scientifically locked during --train-saturate and focus on multi-seed packing",
    )
    p.add_argument(
        "--pack-jobs",
        type=int,
        setting="pack_jobs",
        help="evaluate concurrent co-scheduling makespan & throughput across P jobs (or all --model specs if P=1)",
    )
    p.add_argument(
        "--bg-vram-gb",
        type=float,
        setting="bg_vram_gb",
        help="background occupied VRAM in GiB for residual envelope",
    )
    p.add_argument(
        "--bg-tc-util-pct",
        type=float,
        setting="bg_tc_util_pct",
        help="background Tensor/ALU utilization %% (0..98)",
    )
    p.add_argument(
        "--bg-bw-util-pct",
        type=float,
        setting="bg_bw_util_pct",
        help="background HBM bandwidth utilization %% (0..98)",
    )
    dist = p.add_mutually_exclusive_group()
    dist.add_argument(
        "--dist", type=_parse_parallel_strategy, help="parallel layout, e.g. tp=2,dp=2,zero=1,sp=1"
    )
    dist.add_argument(
        "--recommend-parallel",
        type=int,
        default=None,
        metavar="WORLD_SIZE",
        help="search parallel layouts using --input's leading dimension (or --batch-size for --llm) as global batch size",
    )
    p.add_argument("--interconnect", default=None, help="fabric preset for distributed analysis")
    a = p.parse_args(raw_argv)
    if a.recommend_parallel is None:
        a.recommend_parallel = 0 if a.dist else effective_settings("legacy")["recommend_parallel"]
    if a.recommend_parallel < 0:
        p.error("--recommend-parallel requires a positive world size")
    if a.backward and (not a.advise or a.llm or a.advise_gguf or not a.model):
        raise ValueError("--backward in legacy CLI is only supported with --model ... --advise")
    return a
