"""Lower a graph once; select devices and report policies independently."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from proofline._native import analysis
from proofline._native import graph as kernel
from proofline.config import Configuration, current_config, use_config

from .ir import ComputeDAG
from .phase import Phase
from .storage import StorageLayout, storage_layout
from .trace import (
    CompleteTrace,
    IncompleteTraceError,
    PartialTrace,
    require_complete_dag,
)

if TYPE_CHECKING:
    from proofline._native.engine import Engine
    from proofline.hardware.devices import GPU


_PHASES: dict[Phase, kernel.Phase] = {
    Phase.FORWARD: kernel.Phase.FORWARD,
    Phase.TRAIN_STORE: kernel.Phase.TRAIN_STORE,
    Phase.TRAIN_REMAT: kernel.Phase.TRAIN_REMAT,
}


@dataclass(frozen=True, slots=True)
class CompiledDAG:
    """Reusable immutable numerical snapshot; device sweeps do not revisit Python nodes.

    The topology and byte costs, including tile I/O, belong to the input graph.
    Rebuild the graph when changing a trace assumption or a tile-memory budget.
    """

    name: str
    dtype: str
    n_nodes: int
    n_views: int
    _plan: kernel.Plan = field(repr=False)
    _sram_ratio: float = field(repr=False)
    _config: Configuration = field(repr=False)

    def _machine(self, device: GPU) -> kernel.Machine:
        # A GPU supplies immutable rates; the rule selecting a rate by precision
        # belongs to the plan's policy, even when replayed in another request.
        if self._config is current_config():
            return self._project(device)
        with use_config(self._config):
            return self._project(device)

    def _project(self, device: GPU) -> kernel.Machine:
        from proofline.hardware.devices import GPU
        from proofline.hardware.formats import _dtype_key

        if type(device) is GPU:
            return analysis.dag_target(device.resource_profile(), _dtype_key(self.dtype))
        # Custom hardware adapters can implement the public rate protocol directly.
        return kernel.Machine(
            device.peak_flops(self.dtype), device.BW, device.tau_graph, device.eager_tau
        )

    def estimate(
        self, device: GPU, phase: str | Phase = Phase.TRAIN_STORE
    ) -> kernel.Estimate:
        """Return the kernel's typed SI quantities without report conversion."""
        return self._plan.evaluate(self._machine(device), _PHASES[Phase.parse(phase)])

    def estimate_for(self, engine: Engine, phase: Phase) -> analysis.Analysis:
        """Bind the compiled graph and its thresholds to a pinned native target."""
        return engine.analyze(self._plan, self.dtype, _PHASES[phase], self._sram_ratio)

    def evaluate(
        self, device: GPU, phase: str | Phase = Phase.TRAIN_STORE
    ) -> dict[str, Any]:
        mode: Phase = Phase.parse(phase)
        row: analysis.Analysis = analysis.analyze(
            self._plan, self._machine(device), _PHASES[mode], self._sram_ratio
        )
        return self._report(row, device, mode)

    def sweep(
        self, devices: Sequence[GPU], phase: str | Phase = Phase.TRAIN_STORE
    ) -> list[dict[str, Any]]:
        """Evaluate in request order, keeping repeated devices and releasing the GIL once."""
        mode: Phase = Phase.parse(phase)
        machines: list[kernel.Machine] = [self._machine(device) for device in devices]
        rows: list[analysis.Analysis] = analysis.sweep(
            self._plan, machines, _PHASES[mode], self._sram_ratio
        )
        return [
            self._report(row, device, mode)
            for row, device in zip(rows, devices, strict=True)
        ]

    def evaluate_canonical(
        self, device: GPU, phase: str | Phase = Phase.FORWARD
    ) -> dict[str, Any]:
        """Persistent-execution model for a graph already canonicalized by the compiler."""
        forward: bool = Phase.parse(phase) is Phase.FORWARD
        mode: kernel.Phase = (
            kernel.Phase.PERSISTENT_FORWARD
            if forward
            else kernel.Phase.PERSISTENT_TRAIN
        )
        result: analysis.Analysis = analysis.analyze(
            self._plan, self._machine(device), mode, self._sram_ratio
        )
        row: kernel.Estimate = result.estimate
        return {
            "model": self.name,
            "device": device.name,
            "dtype": self.dtype,
            "phase": "forward" if forward else "train",
            "W_canonical_GFLOP": row.work / 1e9,
            "Q_canonical_min_MB": row.minimum_io / 1e6,
            "S_persistent_steps": row.steps,
            "n_canonical_stages": self.n_nodes,
            "T_canonical_abs_us": row.floor * 1e6,
            "T_canonical_stage_us": row.stages * 1e6,
            "binding": result.binding,
        }

    def _report(
        self, result: analysis.Analysis, device: GPU, phase: Phase
    ) -> dict[str, Any]:
        row: kernel.Estimate = result.estimate
        return {
            "name": self.name,
            "device": device.name,
            "dtype": self.dtype,
            "phase": phase.value,
            "n_nodes": self.n_nodes,
            "n_views": self.n_views,
            "W_fwd_GFLOP": row.forward_work / 1e9,
            "W_bwd_GFLOP": row.backward_work / 1e9,
            "W_tot_GFLOP": row.work / 1e9,
            "Q_min_io_MB": row.minimum_io / 1e6,
            "Q_stage_MB": row.stage_traffic / 1e6,
            "Q_hk_MB": row.minimum_io / 1e6,
            "S_crit_fwd": row.forward_steps,
            "S_crit_bwd": row.backward_steps,
            "S_crit_tot": row.steps,
            "T_abs_floor_us": row.floor * 1e6,
            "T_stage_floor_us": row.stages * 1e6,
            "T_fwd_abs_us": row.forward_floor * 1e6,
            "T_fwd_stage_us": row.forward_stages * 1e6,
            "T_eager_us": row.forward_eager * 1e6,
            "bwd_to_fwd_flops_ratio": result.backward_to_forward_work,
            "remat_preferred_nodes": row.preferred_recomputations,
            "max_throughput_hz": result.maximum_throughput,
            "stage_throughput_hz": result.stage_throughput,
            "binding": result.binding,
        }


def compile_dag(dag: ComputeDAG | CompleteTrace) -> CompiledDAG:
    """Copy the cost projection of a complete graph, validating edges and dependencies."""
    if isinstance(dag, PartialTrace):
        raise IncompleteTraceError(f"Incomplete trace (trace_error): {dag.error}")
    graph: ComputeDAG = dag.graph if isinstance(dag, CompleteTrace) else dag
    # A legacy ComputeDAG is editable even if it was previously complete.
    require_complete_dag(graph)
    dtype: str = graph.dtype
    width: int | None = graph.notes.get("trace_width")
    layout: StorageLayout | None = None
    if width is not None:
        layout = storage_layout(graph.notes["dtype_key"], dtype, width)
        dtype = layout.dtype
    try:
        plan: kernel.Plan
        if layout is None or layout.weight_scale == layout.activation_scale == 1.0:
            plan = kernel.Plan(
                graph.nodes, graph.input_bytes, graph.param_bytes, graph.output_bytes
            )
        else:
            plan = kernel.Plan(
                graph.nodes,
                graph.input_bytes,
                graph.param_bytes,
                graph.output_bytes,
                layout.weight_scale,
                layout.activation_scale,
                layout.parameter_reads(graph),
            )
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot compile graph {graph.name!r}: {exc}") from exc
    config: Configuration = current_config()
    return CompiledDAG(
        graph.name,
        dtype,
        len(graph.nodes),
        int(graph.notes.get("n_view_ops", 0)),
        plan,
        float(config.settings("graph")["sram_binding_ratio"]),
        config,
    )


def evaluate_dag_bounds(
    dag: ComputeDAG, device: GPU, phase: str = "train_store"
) -> dict[str, Any]:
    """One-shot DAG evaluation. Use compile_dag for repeated phases and device sweeps."""
    return compile_dag(dag).evaluate(device, phase)
