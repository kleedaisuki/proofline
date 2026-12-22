"""CPU workloads and semantic projections for the cross-revision benchmark."""

from __future__ import annotations

import itertools
import json
import math
import sys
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


def cases(wanted: set[str]) -> dict[str, Case]:
    import proofline as pl

    suite: dict[str, Case] = {}
    if "program" in wanted:
        path: Path = Path(__file__).with_name("split_k.json")
        spec: Report = json.loads(path.read_text(encoding="utf-8"))["program"]
        if hasattr(pl, "compile_program"):
            compiled: pl.CompiledProgram = pl.compile_program(spec)
            suite["program"] = Case(
                lambda _: compiled.solve(frontier_only=True), search_result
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
