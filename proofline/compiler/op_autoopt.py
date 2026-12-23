"""
op_autoopt -- Assisted Autonomous Operator Optimization Engine (`proofline autoopt`, `proofline_autoopt` MCP).

Closes the complete loop from theoretical algorithmic discovery to verified,
hardware-calibrated operator speedups:

  1. `auto_optimize_operator`: Runs algorithmic discovery (`alg_discover`: E-Graph,
     Einsum+HBL I/O lower bound, Semiring/SSD, or standard kernel family), generates
     a ranked multi-candidate portfolio (baseline, CUDA Graph, HBL/occupancy Triton,
     register-capped variant, launch-coalesced / persistent variant), applies 4
     zero-GPU hard gates (AST/lint, SMEM/reg occupancy, numerical stability, Pareto
     pruning), and emits an executable L2-flushed paired benchmark + parity harness.
  2. `mutate_kernel_from_evidence`: Translates real PTX, `ptxas`, SASS, NCU,
     `locate-error`, and `bench` evidence via `forge_iterate` into concrete mutated
     Triton schedule configs (`BLOCK_M/N/K`, `num_stages`, `num_warps`, `max_regs`,
     `split_k`, `swizzle_xor`, `launch_mode`, `allow_tf32`) and freshly synthesized
     AST-verified kernel code.
  3. `OperatorOptSession`: JSON-persisted stateful multi-round optimization harness
     for coding agents & CLI loops — maintains an online hardware residual calibrator
     (with LOO MAPE tracking), enforces strict parity-before-speedup promotion gates,
     deduplicates mutated configs, and evaluates a 4-state stopping oracle
     (`STOP_NEAR_MODEL_FLOOR`, `STOP_DIMINISHING_RETURNS`, `STOP_BUDGET_REACHED`, `CONTINUE`).
  4. `emit_operator_bench_harness`: Generates a self-contained runnable Python script
     performing warmup, L2 flush, interleaved paired timing, 95% CI, and FP32 parity
     checking whose JSON output feeds directly back into `OperatorOptSession.record_trial`.

Zero NumPy core dependency (Python orchestration + native Proofline solvers).
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from proofline.compiler.tuning.calibration import (
    MultiFactorCalibrator as MultiFactorCalibrator,
)
from proofline.compiler.tuning.harness import (
    emit_operator_bench_harness as emit_operator_bench_harness,
)
from proofline.compiler.tuning.mutations import (
    mutate_kernel_from_evidence as mutate_kernel_from_evidence,
)
from proofline.compiler.tuning.portfolio import (
    auto_optimize_operator as auto_optimize_operator,
)
from proofline.compiler.tuning.search import AUTOOPT_MODES as AUTOOPT_MODES
from proofline.compiler.tuning.session import OperatorOptSession as OperatorOptSession
from proofline.compiler.tuning.toolchain import (
    compile_and_extract_ptx_evidence as compile_and_extract_ptx_evidence,
)

__all__ = (
    "AUTOOPT_MODES",
    "MultiFactorCalibrator",
    "OperatorOptSession",
    "auto_optimize_operator",
    "compile_and_extract_ptx_evidence",
    "emit_operator_bench_harness",
    "format_autoopt_report",
    "mutate_kernel_from_evidence",
)


def format_autoopt_report(report: Mapping[str, Any]) -> str:
    """Format any `op_autoopt` report (`plan`, `proposal`, `trial`, `status`, `mutation`) concisely."""
    kind = str(report.get("kind", "autoopt"))
    lines: list[str] = []
    if kind == "operator_autoopt_plan":
        lines.append(
            f"Proofline AutoOpt [Plan] | mode={report['mode']} | gpu={report['device']} ({report['arch']}) | dtype={report['dtype']}"
        )
        lines.append(
            f"  Floor / Base: model_floor={report['model_floor_us']:.3f} us | baseline={report['baseline_wall_us']:.3f} us | pred_best={report['predicted_best_wall_us']:.3f} us ({report['predicted_max_speedup_x']:.2f}x)"
        )
        ps = report.get("accuracy_pareto_summary")
        if isinstance(ps, Mapping):
            lines.append(
                f"  Pareto      : recipe={ps.get('recommended_recipe_id')} | eps={ps.get('effective_max_rel_error')} | rtol={ps.get('harness_rtol')} | atol={ps.get('harness_atol')}"
            )
        lines.append(f"  Candidates  : {report['n_surviving']} surviving, {report['n_pruned']} pruned on CPU")
        for c in report["surviving_candidates"]:
            lines.append(
                f"    + {c['candidate_id']:<34} wall={c['predicted_wall_us']:>8.3f} us | smem={c['smem_kb']:>5.1f} KB | regs={c['regs_per_thread']:<3} | launch={c['launch_mode']}"
            )
        for p in report["pruned_candidates"][:4]:
            lines.append(f"    - {p['candidate_id']:<34} PRUNED: {', '.join(p.get('prune_reasons', []))}")
        return "\n".join(lines)
    if kind == "operator_autoopt_status":
        lines.append(
            f"Proofline AutoOpt [Status] | gpu={report['gpu']} | round={report['round']}/{report['max_rounds']} | stop={report['stop_status']}"
        )
        lines.append(
            f"  Best        : id={report['best_candidate_id']} | measured={report['best_measured_us']} us | eff={report['best_efficiency']*100:.1f}% of floor ({report['model_floor_us']} us)"
        )
        cal = report.get("calibration") or {}
        lines.append(
            f"  Calibration : model={cal.get('model_type', 'scalar_median')} | scale={cal.get('scale_factor')}x | LOO_MAPE={cal.get('loo_mape_pct')}% | pending={report['n_candidates_pending']}"
        )
        return "\n".join(lines)
    if kind == "operator_autoopt_trial_result":
        t = report["trial"]
        lines.append(
            f"Proofline AutoOpt [Trial R{t['round']}] | id={t['candidate_id']} | measured={t['measured_us']} us | parity={t['parity_passed']} | promoted={report['promoted']}"
        )
        lines.append(
            f"  Next        : stop={report['stop_status']} | spawned={report['spawned_candidate_id']} | best={report['best_candidate_id']} ({report['best_measured_us']} us, eff={report['best_efficiency']*100:.1f}%)"
        )
        if report.get("mutation_changes"):
            lines.append("  Mutations   : " + "; ".join(report["mutation_changes"]))
        return "\n".join(lines)
    return json.dumps(report, indent=2, ensure_ascii=False)
