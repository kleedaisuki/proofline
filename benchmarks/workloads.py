"""CPU workloads and semantic projections for the cross-revision benchmark."""

from __future__ import annotations

import atexit
import itertools
import json
import math
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Report = dict[str, Any]


@dataclass(frozen=True)
class Case:
    # A pass returns the public API's whole result. Field projection is untimed.
    invoke: Callable[[int], Any]
    project: Callable[[Any], Any]


def select(row: Report, *keys: str) -> Report:
    return {key: row[key] for key in keys}


def serving_result(row: Report) -> Report:
    return select(
        row,
        "model",
        "device",
        "quant_label",
        "tp_degree",
        "dp_replicas",
        "fits_vram",
        "meets_slo",
        "best_output_tok_per_s",
        "best_usd_per_1m_output_tokens",
    )


def graph_result(rows: Sequence[Report]) -> list[Report]:
    return [
        select(
            r,
            "phase",
            "n_nodes",
            "W_tot_GFLOP",
            "Q_min_io_MB",
            "S_crit_tot",
            "T_abs_floor_us",
            "T_stage_floor_us",
            "binding",
        )
        for r in rows
    ]


def trace_result(row: Report) -> Report:
    if not row["ok"]:
        raise RuntimeError(row["error"])
    return select(row, "n_ops", "n_kernels", "W_GFLOP", "Q_fused_MB", "T_stage_fwd_us")


def schedule_result(row: Report) -> Report:
    result: Report = select(row, "problem", "n_candidates_evaluated", "n_feasible")
    result["best"] = select(
        row["best_schedule"],
        "schedule_kind",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_K",
        "num_warps",
        "num_stages",
        "split_k",
        "est_effective_us",
    )
    return result


def direct_search(inputs: Report, gpu: Any, dtype: str, element: float) -> Report:
    """Direct Python counterpart to split_k.json, with no expression interpreter."""
    m: int = inputs["m"]
    n: int = inputs["n"]
    k: int = inputs["k"]
    sms: int = gpu.sm_count
    peak: float = gpu.peak_flops(dtype)
    bandwidth: float = gpu.BW
    tau: float = gpu.tau_graph
    smem: float = gpu.sm_sram_bytes
    output: float = element * m * n
    axes: list[list[int]] = [inputs[key] for key in ("bm", "bn", "bk", "split")]
    best: float = math.inf
    feasible: int = 0
    frontier: list[int] = []
    i: int
    bm: int
    bn: int
    bk: int
    split: int
    for i, (bm, bn, bk, split) in enumerate(itertools.product(*axes)):
        if 2 * (bm + bn) * bk * element > smem:
            continue
        feasible += 1
        grid_m: int = (m + bm - 1) // bm
        grid_n: int = (n + bn - 1) // bn
        waves: int = (grid_m * grid_n * split + sms - 1) // sms
        slice_k: int = (k + bk * split - 1) // (bk * split) * bk
        work: int = 2 * waves * sms * bm * bn * slice_k
        written: float = 4 * m * n * split if split > 1 else output
        traffic: float = element * k * (m * grid_n + n * grid_m) + written
        latency: float = max(tau, work / peak, traffic / bandwidth)
        if split > 1:
            latency += max(
                tau, m * n * (split - 1) / peak, (written + output) / bandwidth
            )
        if latency < best:
            best = latency
            frontier.clear()
        if latency == best:
            frontier.append(i)
    return {
        "evaluated": math.prod(map(len, axes)),
        "feasible": feasible,
        "frontier": frontier,
        "rows": [{"id": idx, "metrics": {"latency_s": best}} for idx in frontier],
    }


def search_result(response: Report) -> Report:
    result: Report = select(response, "evaluated", "feasible", "frontier")
    result["winners_us"] = [
        (r["id"], r["metrics"]["latency_s"] * 1e6) for r in response["rows"]
    ]
    return result


def fx_result(row: Report) -> Report:
    if not row["combined_ast_valid"] or not row["cpu_semantic_parity"]["verified"]:
        raise RuntimeError(f"Unverified FX lowering: {row['cpu_semantic_parity']}")
    return {
        "summary": row["summary"],
        "parity": row["cpu_semantic_parity"],
        "groups": [
            select(k, "pattern", "fx_nodes", "output_shape", "hbm_fused_bytes")
            for k in row["kernels"]
        ],
    }


def blueprint_result(row: Report) -> Report:
    if row["status"] != "ok" or row["trace_error"]:
        raise RuntimeError(f"Incomplete blueprint: {row['trace_error']}")
    result: Report = select(
        row, "n_ops_unfused", "n_kernels_fused", "training_step_summary"
    )
    for phase in ("kernels", "backward_kernels"):
        result[phase] = [
            select(k, "kernel_id", "backend", "op_ids", "tile_config", "infeasible")
            for k in row[phase]
        ]
    result["storage"] = [
        select(a, "tensor_id", "decision") for a in row["saved_activations"]
    ]
    return result


def optimization_result(row: Report) -> Report:
    result: Report = select(
        row, "canonical_stats", "pareto_frontier", "schedule_assignments"
    )
    result["plans"] = [
        select(
            plan,
            "plan_id",
            "feasible",
            "activation_budget_status",
            "certified_feasible",
            "est_latency_us_raw",
            "est_hbm_mb_raw",
        )
        for plan in row["counterfactual_plans"]
    ]
    result["schedules"] = [schedule_result(k) for k in row["kernel_schedules"]]
    return result


def replay_case() -> Case:
    """Nested kernel/transfer overlap with a host gap between iterations."""
    from proofline import attribute_from_profiler_trace

    # Synthetic event fixture; disk I/O, JSON decoding and reporting are timed,
    # creation of the file and generation of timestamps are not.
    events: list[Report] = []
    step: int
    i: int
    for step in range(32):
        origin: int = step * 4000
        events.append(
            {
                "ph": "X",
                "cat": "cpu_op",
                "name": f"ProfilerStep#{step}",
                "ts": origin,
                "dur": 3900,
            }
        )
        for i in range(256):
            start: int = origin + 14 * i + 25
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": f"op_{i % 37}",
                    "ts": start,
                    "dur": 8 + i % 11,
                    "args": {"stream": 7},
                }
            )
            if i % 8 == 0:
                events.append(
                    {
                        "ph": "X",
                        "cat": "gpu_memcpy",
                        "name": "Memcpy DtoD",
                        "ts": start + 9,
                        "dur": 23,
                        "args": {"stream": 11, "bytes": 65536},
                    }
                )
    # Direct use by a profiler should be as isolated as the benchmark runner.
    directory: Path = Path(__file__).resolve().parents[1] / ".temp" / "tmp_perf"
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=directory, suffix=".json", delete=False
    ) as fixture:
        path: Path = Path(fixture.name)
        atexit.register(path.unlink, missing_ok=True)
        json.dump({"traceEvents": events}, fixture)
    return Case(
        lambda _: attribute_from_profiler_trace(path),
        lambda report: {k: v for k, v in report.items() if k != "trace_path"},
    )


def domain_cases(wanted: set[str]) -> dict[str, Case]:
    """Public workflows crossing the new application and context boundaries."""
    import proofline as pl

    suite: dict[str, Case] = {}
    if "program_offload" in wanted:
        path: Path = Path(__file__).resolve().parents[1] / "examples" / "offload.toml"
        offload: pl.CompiledProgram = pl.compile_program(path)
        grid: Report = {
            "tokens": [2**i for i in range(1, 13)],
            "hidden": [512, 1024, 4096],
            "resident": [i / 16 for i in range(17)],
        }
        suite["program_offload"] = Case(
            lambda _: offload.solve(grid, frontier_only=True), lambda result: result
        )
    if "attention" in wanted:
        suite["attention"] = Case(
            lambda i: pl.solve_attention_schedule(
                device="h100",
                dtype="bf16",
                num_q_heads=64,
                num_kv_heads=8,
                q_len=1,
                kv_len=8192 + i * 31,
                paged_kv_block_size=16,
                head_dim=128,
                batch=32,
            ),
            lambda row: select(
                row, "problem", "best_schedule", "n_candidates_evaluated", "n_feasible"
            ),
        )
    if "moe" in wanted:
        suite["moe"] = Case(
            lambda i: pl.solve_moe_grouped_gemm_schedule(
                device="h100",
                dtype="bf16",
                num_experts=256,
                total_tokens=4096 + i * 37,
                top_k_experts=8,
                hidden_dim=7168,
                ffn_dim=2048,
                skew_factor=1.5,
            ),
            lambda row: select(
                row,
                "problem",
                "best_schedule",
                "n_candidates_evaluated",
                "n_feasible",
                "routing_stats",
            ),
        )
    if "discovery" in wanted:
        presets: tuple[str, ...] = (
            "mla_decode",
            "mla_output",
            "lora_linear",
            "norm_linear_chain",
            "kronecker_layer",
        )
        suite["discovery"] = Case(
            lambda _: [
                pl.discover_egraph_rewrites(name, "h100", verify_numeric=False)
                for name in presets
            ],
            lambda rows: [
                select(row, "preset", "baseline", "discovered", "rewrite_improved")
                for row in rows
            ],
        )
    if "replay" in wanted:
        suite["replay"] = replay_case()
    if wanted & {"fx", "blueprint", "optimize"}:
        import torch
        from torch import nn

        from examples.quickstart_models import ResidualMLPBlock, TransformerBlock

        if "fx" in wanted:
            torch.manual_seed(7)
            x: torch.Tensor = torch.randn(4, 64, 256)
            mlp: nn.Module = nn.Sequential(
                *(ResidualMLPBlock(256, 1024) for _ in range(8))
            ).eval()
            suite["fx"] = Case(
                lambda _: pl.lower_fx_module_to_triton(mlp, x, "h100", dtype="fp32"),
                fx_result,
            )
        if wanted & {"blueprint", "optimize"}:
            with torch.device("meta"):
                stack: nn.Module = nn.Sequential(
                    *(TransformerBlock() for _ in range(4))
                )
            suite["blueprint"] = Case(
                lambda _: pl.plan_fusion_blueprint(
                    stack,
                    (1, 256, 512),
                    "h100",
                    dtype="bf16",
                    eval_mode=False,
                    include_backward=True,
                    max_regs_per_thread=192,
                ),
                blueprint_result,
            )
            suite["optimize"] = Case(
                lambda _: pl.optimize_module(
                    stack,
                    (1, 256, 512),
                    "h100",
                    dtype="bf16",
                    depth="warp",
                    top_k=3,
                    max_regs_per_thread=192,
                ),
                optimization_result,
            )
    return suite


def cases(wanted: set[str]) -> dict[str, Case]:
    import proofline as pl

    suite: dict[str, Case] = {}
    if wanted & {"program", "program_override"}:
        path: Path = Path(__file__).with_name("split_k.json")
        spec: Report = json.loads(path.read_text(encoding="utf-8"))["program"]
        if "program_override" in wanted or hasattr(pl, "compile_program"):
            compiled: pl.CompiledProgram = pl.compile_program(spec)
            suite["program"] = Case(
                lambda _: compiled.solve(frontier_only=True), search_result
            )
            # Retain K and split-factor grids; narrow only the M and N tiles.
            override: Report = {"bm": [32, 64, 96, 128], "bn": [32, 64, 96, 128]}
            suite["program_override"] = Case(
                lambda _: compiled.solve(override, frontier_only=True),
                lambda result: result,
            )
        else:
            gpu: pl.GPU = pl.GPU_PRESETS[spec["device"]]
            width: float = pl.dtype_bytes(spec["dtype"])
            suite["program"] = Case(
                lambda _: direct_search(spec["inputs"], gpu, spec["dtype"], width),
                search_result,
            )
    if wanted & {"quantization", "serving", "cluster"}:
        cfg: pl.LLMConfig = pl.deepseek_v3_config()
        b200: pl.GPU = pl.GPU_PRESETS["b200"]
        suite["quantization"] = Case(
            lambda _: pl.llm_quantization_sweep(
                cfg, b200, prompt_len=4096, gen_len=512
            ),
            lambda rows: [
                select(
                    r, "quant_label", "T_decode_total_ms", "TTFT_ms", "vram_kv_cache_GB"
                )
                for r in rows
            ],
        )
        suite["serving"] = Case(
            lambda _: pl.analyze_serving_slo(
                cfg, "8xb200", prompt_len=4096, gen_len=512, quant="fp8"
            ),
            serving_result,
        )
        suite["cluster"] = Case(
            lambda _: pl.recommend_cluster_training(
                cfg, "gb200", world_size=2048, seq_len=4096, quant="fp8"
            ),
            lambda r: select(
                r, "num_candidates_evaluated", "num_fitting", "top_candidates"
            ),
        )

    h100: pl.GPU = pl.GPU_PRESETS["h100"]
    if wanted & {"gemm", "gemm_cached"}:
        # Unique M for each recorded call. Repeating one shape measures
        # reconstruction from a cached search, not the scheduling algorithm.
        def gemm(i: int) -> Report:
            return pl.solve_gemm_schedule(
                256 + 56 * i, 14336, 4096, device=h100, dtype="bf16"
            )

        suite["gemm"] = Case(gemm, schedule_result)
        suite["gemm_cached"] = Case(lambda _: gemm(0), schedule_result)

    if wanted & {"trace", "bounds", "sweep", "prepare_sweep"}:
        import torch
        from torch import nn

        from examples.quickstart_models import TransformerBlock

        shape: tuple[int, int, int] = (1, 256, 512)
        with torch.device("meta"):
            block: nn.Module = TransformerBlock()
        suite["trace"] = Case(
            lambda _: pl.analyze(block, shape, h100, dtype="bf16"), trace_result
        )

        if wanted & {"bounds", "sweep", "prepare_sweep"}:
            with torch.device("meta"):
                model: nn.Module = nn.Sequential(
                    *(TransformerBlock() for _ in range(24))
                )
            dag: pl.ComputeDAG = pl.dag_from_torch_module(
                model, shape, dtype="bf16", gpu=h100
            )
            if dag.notes.get("trace_error") or not dag.nodes:
                raise RuntimeError(
                    f"Failed to trace Transformer: {dag.notes.get('trace_error')}"
                )
            devices: list[pl.GPU] = [
                pl.GPU_PRESETS[key]
                for key in (
                    "v100",
                    "a100",
                    "rtx4090",
                    "rtx5090_measured",
                    "h100",
                    "h200",
                    "b200",
                    "mi355x",
                )
            ]
            phases: tuple[str, ...] = ("forward", "train_store", "train_remat")

            def bounds(_: int) -> list[Report]:
                return [
                    pl.evaluate_dag_bounds(dag, d, phase=p)
                    for p in phases
                    for d in devices
                ]

            suite["bounds"] = Case(bounds, graph_result)
            # Compare the same set of device/phase reports either through the
            # original API, or through one explicitly prepared graph.
            if hasattr(pl, "compile_dag"):
                prepared: pl.CompiledDAG = pl.compile_dag(dag)

                def sweep(plan: pl.CompiledDAG) -> list[Report]:
                    return [
                        row for phase in phases for row in plan.sweep(devices, phase)
                    ]

                suite["sweep"] = Case(lambda _: sweep(prepared), graph_result)
                suite["prepare_sweep"] = Case(
                    lambda _: sweep(pl.compile_dag(dag)), graph_result
                )
            else:
                suite["sweep"] = suite["prepare_sweep"] = suite["bounds"]
    suite.update(domain_cases(wanted))
    return suite


def measure(case: Case, index: int, count: int) -> Report:
    start: int = time.perf_counter_ns()
    cpu_start: int = time.process_time_ns()
    result: Any = None
    for _ in range(count):
        result = case.invoke(index)
    cpu: int = time.process_time_ns() - cpu_start
    wall: int = time.perf_counter_ns() - start
    return {
        "count": count,
        "wall_us": wall / (count * 1e3),
        "cpu_us": cpu / (count * 1e3),
        "witness": case.project(result),
    }


if __name__ == "__main__":
    import proofline

    root: Path = Path(sys.argv[1])
    if Path(proofline.__file__).resolve().parent != root / "proofline":
        raise ImportError(f"Requested {root}, imported {proofline.__file__}")
    workloads: dict[str, Case] = cases(set(sys.argv[2:]))
    metadata: Report = {
        "version": proofline.__version__,
        "native": getattr(sys.modules.get("proofline._native"), "__file__", None),
        "torch": getattr(sys.modules.get("torch"), "__version__", None),
        "program": "program" in workloads and hasattr(proofline, "compile_program"),
        "sweep": "sweep" in workloads and hasattr(proofline, "compile_dag"),
    }
    print(json.dumps(metadata), flush=True)
    request: str
    for request in sys.stdin:
        name: str
        index: int
        count: int
        name, index, count = json.loads(request)
        sample: Report = measure(workloads[name], index, count)
        print(json.dumps(sample, allow_nan=False), flush=True)
