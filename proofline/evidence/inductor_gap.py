"""Extract and compare kernel groups from generated Inductor code."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native import attribution
from proofline.config import settings
from proofline.evidence._shapes import _prod
from proofline.hardware.devices import GPU, dtype_bytes, parse_device_spec

if TYPE_CHECKING:
    import torch.nn as nn


_INDUCTOR_CALL_RE = re.compile(
    r"(?:^|\s)(triton_(?:poi|red|per|tem)_fused_[A-Za-z0-9_]+|extern_kernels\.[A-Za-z0-9_]+)(?:\.run)?\s*\("
)
_INDUCTOR_ALLOC_RE = re.compile(
    r"empty_strided(?:_cuda|_cpu)?\(\(([^)]+)\)\s*,\s*\([^)]*\)\s*,\s*torch\.([a-z0-9_]+)"
)


def parse_inductor_code(source_or_path: str | Path) -> dict[str, Any]:
    """Parse TorchInductor `output_code.py` (or a `TORCH_COMPILE_DEBUG` folder) to extract realized kernels and fusion breaks."""
    src_text = ""
    src_path = ""
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str) and os.path.exists(source_or_path)
    ):
        p = Path(source_or_path)
        if p.is_dir():
            cands = sorted(p.rglob("output_code.py"))
            if not cands:
                raise FileNotFoundError(f"no output_code.py found under {p}")
            p = cands[0]
        src_path = str(p)
        src_text = p.read_text(encoding="utf-8", errors="replace")
    else:
        src_text = str(source_or_path)

    # Inspect `def call(args):` body if present, otherwise scan whole snippet
    call_start = src_text.find("def call(")
    body = src_text[call_start:] if call_start >= 0 else src_text

    kernels: list[dict[str, Any]] = []
    for ln_no, line in enumerate(body.splitlines(), start=1):
        m = _INDUCTOR_CALL_RE.search(line)
        if m:
            kname = m.group(1)
            ktype = "extern" if kname.startswith("extern_kernels.") else kname.split("_")[1]
            kernels.append({"line": ln_no, "kernel": kname, "kind": ktype})

    intermediate_bytes = 0.0
    n_allocs = 0
    for m in _INDUCTOR_ALLOC_RE.finditer(body):
        dims_str, dt_name = m.group(1), m.group(2)
        dims = [int(x.strip()) for x in dims_str.split(",") if x.strip().isdigit()]
        if dims:
            intermediate_bytes += float(_prod(dims)) * float(dtype_bytes(dt_name))
            n_allocs += 1

    # Detect consecutive Triton fusion breaks (backwards-compatible) + separate extern GEMM epilogue candidates
    fusion_breaks: list[dict[str, Any]] = []
    extern_epilogue_candidates: list[dict[str, Any]] = []
    for i in range(len(kernels) - 1):
        a, b = kernels[i], kernels[i + 1]
        if a["kind"] in ("poi", "red", "per") and b["kind"] in ("poi", "red", "per"):
            if a["kind"] == "poi" and b["kind"] in ("red", "per"):
                reason = "pointwise_to_reduction_axis_or_multi_consumer_break"
            elif a["kind"] in ("red", "per") and b["kind"] == "poi":
                reason = "reduction_epilogue_not_fused_into_producer"
            else:
                reason = "consecutive_triton_elementwise_or_reduction_unfused"
            fusion_breaks.append(
                {
                    "line": b["line"],
                    "prev_kernel": a["kernel"],
                    "next_kernel": b["kernel"],
                    "reason": reason,
                }
            )
        elif a["kind"] == "extern" and b["kind"] == "poi":
            extern_epilogue_candidates.append(
                {
                    "line": b["line"],
                    "prev_kernel": a["kernel"],
                    "next_kernel": b["kernel"],
                    "reason": "extern_gemm_epilogue_not_fused (candidate for cuBLASLt/CUTLASS EVT or Triton GEMM epilogue)",
                }
            )

    return {
        "source": src_path or "<inline>",
        "n_kernels": len(kernels),
        "n_triton_kernels": sum(1 for k in kernels if k["kind"] != "extern"),
        "n_extern_kernels": sum(1 for k in kernels if k["kind"] == "extern"),
        "n_intermediate_allocs": n_allocs,
        "intermediate_alloc_MB": round(intermediate_bytes / 1e6, 4),
        "n_fusion_breaks": len(fusion_breaks),
        "fusion_breaks": fusion_breaks,
        "extern_epilogue_candidates": extern_epilogue_candidates,
        "kernels": kernels,
    }


def analyze_inductor_gap(
    model: nn.Module,
    example_input: Any,
    inductor_source: str | Path,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
) -> dict[str, Any]:
    """Compare realized TorchInductor `output_code.py` kernels/spills against Proofline's canonical optimal `G*`."""
    from proofline.compiler.canonical import canonical_report

    if dtype is None:
        dtype = settings("analysis")["dtype"]
    device: GPU = parse_device_spec(gpu if gpu is not None else settings("analysis")["gpu"])[0]

    from proofline.evidence.ptx_perf import inspect_inductor_kernels

    ind = parse_inductor_code(inductor_source)
    ind_kernels = inspect_inductor_kernels(inductor_source, device=device)
    canon = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="fwd")
    canon_nodes = int(
        canon.get("n_canonical_nodes")
        or canon.get("canonical_nodes")
        or (canon.get("canonical_stats") or {}).get("canonical_nodes")
        or canon.get("n_nodes", 1)
    )
    canon_q_mb: float = float(canon["Q_canonical_min_MB"])
    gap: attribution.FusionGap = attribution.estimate_fusion_gap(
        launches=int(ind["n_kernels"]),
        canonical_nodes=canon_nodes,
        intermediate_mb=float(ind["intermediate_alloc_MB"]),
        canonical_traffic_mb=canon_q_mb,
        launch_seconds=float(device.tau_graph),
        bytes_per_second=float(device.BW),
    )
    t_canon_us = float(canon.get("T_canonical_abs_us", canon.get("T_canonical_stage_us", 0.0)))

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "inductor_kernels": ind["n_kernels"],
        "canonical_optimal_nodes": canon_nodes,
        "extra_kernel_launches": gap.extra_launches,
        "n_fusion_breaks": ind["n_fusion_breaks"],
        "fusion_breaks": ind["fusion_breaks"],
        "extern_epilogue_candidates": ind["extern_epilogue_candidates"],
        "inductor_intermediate_alloc_MB": ind["intermediate_alloc_MB"],
        "canonical_Q_min_MB": round(canon_q_mb, 4),
        "T_canonical_floor_us": round(t_canon_us, 3),
        "est_inductor_fusion_gap_us": round(gap.total_us, 3),
        "breakdown_us": {
            "extra_launch_us": round(gap.launch_us, 3),
            "extra_hbm_spill_us": round(gap.spill_us, 3),
        },
        "triton_kernel_details": ind_kernels["kernels"],
    }
