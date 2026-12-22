"""Proofline schedule command support."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from proofline.commands.application import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import _parse_cli_nonempty_str

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="schedule",
        prog="proofline schedule",
        description="Direct low-level discrete kernel schedule solver for Attention/MLA, MoE Grouped GEMM, Fused Reductions, or Dense GEMM.",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="family", required=True)

    def _add_common(sp: CommandParser, family: str) -> None:
        sp.add_argument("--gpu", setting="gpu")
        sp.add_argument(
            "--policy",
            setting=f"{family}_policy",
            type=_parse_cli_nonempty_str,
            help="Named search space in catalogs.schedules (GEMM) or catalogs.nongemm",
        )
        sp.add_argument("--dtype", setting="dtype")
        sp.add_argument("--top-k", type=int, setting="top_k")
        sp.add_argument("--max-regs", type=int, setting="max_regs")
        sp.add_argument("--json", action="store_true")

    sp_attn: CommandParser = sub.add_parser(
        "attention", help="FlashAttention / GQA / MLA / FlashDecoding / Paged-KV schedule", allow_abbrev=False
    )
    _add_common(sp_attn, "attention")
    sp_attn.add_argument("--kv-dtype", setting="kv_dtype")
    sp_attn.add_argument("--batch", type=int, setting="batch")
    sp_attn.add_argument("--heads", type=int, setting="heads")
    sp_attn.add_argument("--kv-heads", type=int, setting="kv_heads")
    sp_attn.add_argument("--q-len", type=int, setting="q_len")
    sp_attn.add_argument("--kv-len", type=int, setting="kv_len")
    sp_attn.add_argument("--head-dim", type=int, setting="head_dim")
    sp_attn.add_argument("--v-head-dim", type=int, setting="v_head_dim")
    sp_attn.add_argument("--mla-rank", type=int, setting="mla_rank")
    sp_attn.add_argument("--mla-rope-dim", type=int, setting="mla_rope_dim")
    sp_attn.add_argument("--paged-kv-block", type=int, setting="paged_kv_block")
    sp_attn.add_argument("--causal", action=argparse.BooleanOptionalAction, setting="causal")

    sp_moe: CommandParser = sub.add_parser(
        "moe", help="MoE Grouped GEMM routing skew & persistent schedule", allow_abbrev=False
    )
    _add_common(sp_moe, "moe")
    sp_moe.add_argument("--weight-dtype", setting="weight_dtype")
    sp_moe.add_argument("--experts", type=int, setting="experts")
    sp_moe.add_argument("--tokens", type=int, setting="tokens")
    sp_moe.add_argument("--top-k-experts", type=int, setting="top_k_experts")
    sp_moe.add_argument("--hidden", type=int, setting="hidden")
    sp_moe.add_argument("--ffn", type=int, setting="ffn")
    sp_moe.add_argument("--skew", type=float, setting="skew")
    sp_moe.add_argument("--routing-counts", default=None, help="Comma-separated per-expert token counts")
    sp_moe.add_argument("--gated-mlp", action=argparse.BooleanOptionalAction, setting="gated_mlp")
    sp_moe.add_argument("--ungated", dest="gated_mlp", action="store_false", default=argparse.SUPPRESS)

    sp_red: CommandParser = sub.add_parser(
        "reduction",
        help="Row-wise fused reduction (RMSNorm/LayerNorm/Softmax/CE) schedule",
        allow_abbrev=False,
    )
    _add_common(sp_red, "reduction")
    sp_red.add_argument(
        "--op",
        type=_parse_cli_nonempty_str,
        setting="op",
        help="Named reduction operation in the active catalog",
    )
    sp_red.add_argument("--rows", type=int, setting="rows")
    sp_red.add_argument("--hidden", type=int, setting="hidden")

    sp_gemm: CommandParser = sub.add_parser(
        "gemm", help="Dense GEMM competitive tile/Split-K/Stream-K schedule", allow_abbrev=False
    )
    _add_common(sp_gemm, "gemm")
    sp_gemm.add_argument("--batch", type=int, setting="batch")
    sp_gemm.add_argument("--m", type=int, setting="m")
    sp_gemm.add_argument("--n", type=int, setting="n")
    sp_gemm.add_argument("--k", type=int, setting="k")
    sp_gemm.add_argument("--z3", "--formal-z3", dest="z3", action="store_true")

    return p.parse_args(argv)


def solve_schedule(
    family: str,
    *,
    device: GPU,
    kwargs: dict[str, Any],
    use_z3: bool = False,
) -> dict[str, Any]:
    """Solve one validated CLI/MCP request; the certificate shares its search domain."""
    if family == "gemm":
        from proofline.scheduling.schedule_solver import (
            prove_schedule_z3,
            solve_gemm_schedule,
        )

        report: dict[str, Any] = solve_gemm_schedule(device=device, **kwargs)
        if use_z3:
            # top_k restricts display, not the domain over which Z3 reasons.
            domain: dict[str, Any] = {k: v for k, v in kwargs.items() if k != "top_k"}
            report["z3_certificate"] = prove_schedule_z3(device=device, **domain)
        return report
    if use_z3:
        raise ValueError("Schedule certificates are only supported for GEMM")
    if family == "attention":
        from proofline.scheduling.non_gemm_solvers import solve_attention_schedule

        return solve_attention_schedule(device=device, **kwargs)
    if family == "moe":
        from proofline.scheduling.non_gemm_solvers import (
            solve_moe_grouped_gemm_schedule,
        )

        return solve_moe_grouped_gemm_schedule(device=device, **kwargs)
    if family == "reduction":
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule

        return solve_fused_reduction_schedule(device=device, **kwargs)
    raise ValueError(f"Unknown schedule family: {family!r}")


def _cmd_schedule(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)

    gpu: GPU = _parse_single_gpu_spec(a.gpu, command="proofline schedule")
    params: dict[str, Any] = {
        "dtype": a.dtype,
        "max_regs_per_thread": a.max_regs,
        "top_k": a.top_k,
    }
    if a.policy is not None:
        params["policy"] = a.policy
    if a.family == "attention":
        params.update(
            batch=a.batch,
            num_q_heads=a.heads,
            num_kv_heads=a.kv_heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            v_head_dim=a.v_head_dim,
            causal=a.causal,
            kv_dtype=a.kv_dtype,
            mla_kv_lora_rank=a.mla_rank,
            mla_rope_dim=a.mla_rope_dim,
            paged_kv_block_size=a.paged_kv_block,
        )
    elif a.family == "moe":
        counts: list[int] | None = None
        if a.routing_counts is not None:
            raw_counts: list[str] = a.routing_counts.split(",")
            if any(not x.strip() for x in raw_counts):
                raise ValueError(
                    f"--routing-counts must be a non-empty comma-separated list of non-negative integers without missing slots, got {a.routing_counts!r}"
                )
            counts = [int(x.strip()) for x in raw_counts]
        params.update(
            num_experts=a.experts,
            total_tokens=a.tokens,
            top_k_experts=a.top_k_experts,
            hidden_dim=a.hidden,
            ffn_dim=a.ffn,
            routing_counts=counts,
            skew_factor=a.skew,
            gated_mlp=a.gated_mlp,
            weight_dtype=a.weight_dtype,
        )
    elif a.family == "reduction":
        params.update(num_rows=a.rows, hidden_dim=a.hidden, op_kind=a.op)
    else:
        params.update(m=a.m, n=a.n, k=a.k, batch=a.batch)

    rep: dict[str, Any] = solve_schedule(
        a.family,
        device=gpu,
        kwargs=params,
        use_z3=a.family == "gemm" and a.z3,
    )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    best: dict[str, Any] = rep.get("best_schedule") or {}
    print(
        f"[Schedule:{a.family}] {rep.get('device')} ({rep.get('arch')}) | feasible={rep.get('n_feasible')}/{rep.get('n_candidates_evaluated')}"
    )
    if best:
        print(
            f"  Best [{best.get('schedule_kind')}]: est={best.get('est_effective_us')} us ({best.get('binding')}) | occ={best.get('occupancy_pct')}%"
        )
    z3c: dict[str, Any] | None = rep.get("z3_certificate")
    if isinstance(z3c, dict):
        print(
            f"  [Z3 Certificate] status={z3c.get('status')} | solver={z3c.get('solver')} | "
            f"roofline_floor={z3c.get('abs_roofline_floor_us')} us"
        )
    for c in rep.get("top_candidates") or []:
        print(f"  - {c}")
