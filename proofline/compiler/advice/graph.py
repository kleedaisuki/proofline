"""Render native graph recommendations. The renderer never chooses a schedule or scores an edit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, TypeAlias

from proofline._native import advice as native
from proofline._native.analysis import TraceCheck
from proofline.compiler.advice.prescriptions import GraphPrescription
from proofline.compiler.plans.policy import Pipeline
from proofline.graph.ir import OpNode
from proofline.hardware.devices import GPU

Report: TypeAlias = dict[str, Any]
Gradient: TypeAlias = tuple[str, str, float, bool, str, Report]
Description: TypeAlias = tuple[str, str, bool, str, Report]


def _skinny_rows(operations: list[native.Starved]) -> tuple[list[Report], str]:
    hints: list[str] = []
    entries: list[Report] = []
    for op in operations:
        entry: Report = {
            "id": op.node,
            "shape_mnk": tuple(op.shape[:3]),
            "naive_ctas": op.ctas,
            "sm_occ": round(op.occupancy, 3),
            "realizable_saved_us": round(op.recovered_us, 3),
        }
        best = op.best
        if best is not None:
            kind, tile, split, ctas, efficiency, workspace = best
            mib: float = round(workspace / 2**20, 3)
            entry["best_schedule"] = {
                "kind": kind,
                "tile": tile,
                "split_k": split,
                "ctas": ctas,
                "wave_efficiency": efficiency,
                "workspace_mib": mib,
            }
            if len(hints) < 2:
                hints.append(
                    f"{kind} {tile[0]}x{tile[1]}x{tile[2]} "
                    f"(split_k={split}, {ctas} CTAs, ws={mib:.2f} MiB)"
                )
        entries.append(entry)
    return entries, f" Top solved candidate(s): {'; '.join(hints)}." if hints else ""


def _layout(layout: Report) -> Description:
    copies: int = int(layout["n_copy_events"])
    hotspots: int = int(layout["n_coalescing_hotspots"])
    alignment: int = int(layout["n_alignment_issues"])
    labels: list[str] = []
    if copies:
        labels.append(
            f"{copies} copy/layout op(s) ({layout['total_explicit_copy_mb']:.2f} MB)"
        )
    if hotspots:
        labels.append(f"{hotspots} warp-coalescing hotspot(s)")
    if alignment:
        labels.append(f"{alignment} sub-16B alignment issue(s)")
    hint: str = (
        layout["layout_plans"][0]["title"]
        if layout["layout_plans"]
        else "Eliminate layout-thrash `.contiguous()` copies and align innermost dims to 16B for `LDG.128`/TMA."
    )
    return (
        "tensor_layout_and_coalescing",
        ", ".join(labels),
        True,
        f"{hint} (DERIVED stride/sector audit; verify downstream op layout compatibility before changing memory_format).",
        {
            "n_copy_events": copies,
            "total_explicit_copy_mb": layout["total_explicit_copy_mb"],
            "n_coalescing_hotspots": hotspots,
            "n_alignment_issues": alignment,
            "layout_plans": layout["layout_plans"][:3],
        },
    )


@dataclass(frozen=True, slots=True)
class GraphAdvice:
    plan: native.Advice
    checked: TraceCheck
    summary: Report
    nodes: dict[int, OpNode]
    canonical: Report
    layout: Report
    device: GPU
    policy: Pipeline
    gradients: list[Gradient]

    def prescriptions(self) -> list[Report]:
        result: list[Report] = []
        siblings: list[native.Siblings] = self.plan.siblings
        for rank, row in enumerate(self.plan.ranked, start=1):
            category, target, lossless, action, details = self._describe(row, siblings)
            prescription: GraphPrescription = GraphPrescription(
                rank=rank,
                category=category,
                target=target,
                saved_us=round(row.saved_us, 3),
                share_of_headroom_pct=round(row.share_percent, 1),
                lossless=lossless,
                action=action,
                details=details,
            )
            result.append(asdict(prescription))
        return result

    def _describe(
        self, row: native.Recommendation, siblings: list[native.Siblings]
    ) -> Description:
        match row.change:
            case native.Change.EPILOGUE:
                kernels: int = self.summary["n_kernels"]
                stages: int = self.checked.stage_count
                mb: float = self.plan.spill_bytes / 1e6
                return (
                    "epilogue_and_graph_fusion",
                    f"{kernels} kernels -> {stages} fused stages",
                    True,
                    (
                        "Fuse pointwise/norm/residual chains (`torch.compile` / Triton epilogue + CUDA Graph) to eliminate "
                        f"{kernels - stages} kernel launches and {mb:.2f} MB intermediate HBM spills."
                    ),
                    {
                        "unfused_kernels": kernels,
                        "fused_stages": stages,
                        "eliminated_hbm_MB": mb,
                    },
                )
            case native.Change.SIBLINGS:
                group: native.Siblings = siblings[row.index]
                ids: list[int] = group.nodes
                names: str = "+".join(
                    f"{self.nodes[i].name}(id={i})" for i in ids[:4]
                ) + ("..." if len(ids) > 4 else "")
                return (
                    "horizontal_sibling_fusion",
                    names,
                    True,
                    (
                        f"Concatenate {len(ids)} sibling projections sharing input activation into one combined weight matrix "
                        f"to save {group.saved_bytes / 1e6:.2f} MB duplicate reads, {len(ids) - 1} barriers, and {group.wave_seconds * 1e6:.2f} us SM wave tail waste."
                    ),
                    {
                        "n_siblings": len(ids),
                        "node_ids": ids,
                        "saved_read_MB": group.saved_bytes / 1e6,
                    },
                )
            case native.Change.ATTENTION:
                count: int = int(self.canonical["manual_sdpa_collapsed"])
                saved_mb: float = float(self.canonical["manual_sdpa_saved_MB"])
                return (
                    "flash_attention_fusion",
                    f"{count} manual QK^T->Softmax->PV subgraph(s)",
                    True,
                    (
                        "Replace manual `(Q @ K.transpose(-2, -1)) * scale -> softmax -> @ V` with `F.scaled_dot_product_attention` "
                        f"to eliminate {saved_mb:.2f} MB of O(N^2) intermediate HBM materialization."
                    ),
                    {"subgraphs": count, "saved_MB": saved_mb},
                )
            case native.Change.ALGEBRAIC:
                return (
                    "canonical_algebraic_simplification",
                    f"{self.plan.algebraic_ops} redundant/reassociable ops",
                    True,
                    (
                        "Apply `optimize_fx_module` / canonical graph cleanup (zero-state unrolling, loop-invariant hoisting, "
                        f"eval Conv+BN folding, and Matrix-Chain DP) to cut {self.plan.algebraic_gflops:.4f} GFLOPs across {self.plan.algebraic_ops} ops."
                    ),
                    dict(self.canonical),
                )
            case native.Change.RETILE:
                items, hints = _skinny_rows(self.plan.starved)
                return (
                    "sm_wave_starvation_split_k",
                    f"{len(items)} skinny GEMM node(s) (<{self.policy.wave.skinny_below:.0%} of {self.device.sm_count} SMs)",
                    True,
                    (
                        "Retile narrow projections or use Split-K/Stream-K (pricing FP32 workspace & reduction cost) on "
                        f"{len(items)} GEMM(s) launching fewer CTAs than {self.device.sm_count} SMs.{hints}"
                    ),
                    {
                        "skinny_nodes": items[:8],
                        "node_ids": [item["id"] for item in items],
                    },
                )
            case native.Change.LAYOUT:
                return _layout(self.layout)
            case native.Change.REUSE:
                steps: int = self.summary["max_param_reuse"]
                reused_mb: float = self.checked.estimate.repeated_bytes / 1e6
                return (
                    "recurrent_l2_residency_and_cudagraph",
                    f"{steps}-step weight-shared loop ({reused_mb:.2f} MB reused in L2)",
                    True,
                    (
                        f"Capture the {steps}-step weight-shared rollout inside `torch.cuda.CUDAGraph` "
                        "(on a dedicated stream with `capture_error_mode='thread_local'`; disable background `DataLoader(pin_memory=True)` "
                        f"during capture) so shared weights stay resident in the {self.device.sram_bytes / 1e6:.0f} MB L2 cache across steps "
                        "instead of paying Python dispatch and cold HBM reload overhead."
                    ),
                    {
                        "reuse_steps": steps,
                        "reused_param_MB": round(reused_mb, 3),
                        "T_l2_recurrent_us": round(
                            self.checked.estimate.cached_forward * 1e6, 3
                        ),
                    },
                )
            case native.Change.PANEL:
                panels: list[str] = [
                    op.name for op in self.nodes.values() if op.kind == "linalg_decomp"
                ]
                syncs: dict[str, int] = self.summary["host_sync_ops"]
                calls: int = sum(syncs.values())
                return (
                    "linalg_panel_serialization_and_sync",
                    f"{len(panels)} decomposition op(s) ({', '.join(sorted(set(panels)))})",
                    self.plan.small_panels == 0,
                    (
                        f"cuSOLVER panel factorizations incur O(rank) intra-kernel panel dependencies and {calls} implicit host error-check sync(s) "
                        f"(blocking `CUDAGraph` capture). For small subspace rank <= {self.policy.advice.small_rank}, compare fixed-step Tensor-Core "
                        "Newton-Schulz / Cayley / Gram-Schmidt orthogonalization."
                    ),
                    {
                        "count": len(panels),
                        "small_rank_count": self.plan.small_panels,
                        "total_host_sync_calls": calls,
                        "host_sync_ops": dict(syncs),
                    },
                )
            case native.Change.SCATTER:
                return (
                    "scatter_atomic_contention_csr",
                    f"{self.plan.scatters} scatter/index_add node(s) (max fan-in={self.plan.max_fan_in:.1f} edges/node)",
                    True,
                    (
                        "Sort edge indices by destination node once per graph and replace random `index_add`/`scatter_reduce` "
                        f"(fan-in {self.plan.max_fan_in:.1f}) with coalesced CSR segment reduction to avoid L2 atomic RMW serialization."
                    ),
                    {
                        "count": self.plan.scatters,
                        "max_fan_in": round(self.plan.max_fan_in, 2),
                    },
                )
            case native.Change.GRADIENT:
                category, target, _, lossless, action, details = self.gradients[
                    row.index
                ]
                return category, target, lossless, action, details
        raise ValueError(f"Unknown recommendation: {row.change}")
