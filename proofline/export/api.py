"""Source-level PyTorch compilation; exported models run independently of Proofline."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import nn

    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.devices import GPU

    from .capture import Captured
    from .compilation import Compilation, Options


@dataclass(frozen=True, slots=True)
class SourceExport:
    """Locations and the exact evidence recorded in optimization.json."""

    output: Path | None
    patch: Path | None
    manifest: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.manifest,
            "output": str(self.output) if self.output is not None else None,
            "patch": str(self.patch) if self.patch is not None else None,
        }


@dataclass(frozen=True, slots=True, eq=False)
class SourcePlan:
    """A fixed rewrite decision plus host bindings to the author's live state.

    Both materializers use exactly the same edited sources. The plan holds
    references to the original parameters, not copies of their tensor data.
    """

    _unit: Captured = field(repr=False)
    _plan: Compilation = field(repr=False)
    device: GPU = field(repr=False)

    @property
    def model(self) -> nn.Module:
        """The exact source-bound instance used for planning, including meta tensors."""
        return self._unit.model

    @property
    def example_inputs(self) -> TensorInputs:
        """Inputs corresponding to the model's actual invocation, ready for tracing."""
        return self._unit.call.inputs

    @property
    def dtype(self) -> str:
        return self._unit.call.dtype

    @property
    def plan_id(self) -> str:
        return str(self._plan.manifest["plan_id"])

    @classmethod
    def prepare(cls, unit: Captured, options: Options) -> SourcePlan:
        """Plan an already captured program against a resolved target and policy."""
        from .compilation import prepare

        return cls(unit, prepare(unit, options), options.target.gpu)

    def explain(self) -> dict[str, Any]:
        """Return a detached, JSON-ready explanation with stable decision identities."""
        result: dict[str, Any] = json.loads(
            json.dumps(self._plan.manifest, allow_nan=False)
        )
        return result

    def compile(self) -> nn.Module:
        """Bind the plan to live weights, or instantiate a selector on the host."""
        from .live import materialize

        unit: Captured = self._unit
        plan: Compilation = self._plan
        model: nn.Module = unit.model
        if unit.instantiate is not None:
            model = unit.instantiate().train(plan.manifest["mode"] == "training")
        return materialize(
            model,
            plan.entry.original,
            plan.entry.source,
            plan.entry.helpers,
            path=unit.path,
            extra={
                path: (file.original, file.source, file.helpers)
                for path, file in plan.dependencies.items()
            },
        )

    def export(
        self, output: Path | str | None = None, *, patch: Path | str | None = None
    ) -> SourceExport:
        """Publish the prepared region edits without retracing or reoptimizing."""
        from .packaging import publish
        from .replay import scripts

        unit: Captured = self._unit
        plan: Compilation = self._plan
        if "<locals>" in unit.symbol:
            raise ValueError(
                "Use a module-level factory for disk export of a function-local model"
            )
        directory: Path | None = Path(output) if output is not None else None
        diff: Path | None = Path(patch) if patch is not None else None
        metadata: dict[str, Any] = publish(
            unit.path,
            unit.symbol,
            plan.entry.source,
            plan.entry.helpers,
            output=directory,
            patch=diff,
            manifest=plan.manifest,
            support=scripts(),
            expected={
                unit.path: plan.entry.original,
                **{path: file.original for path, file in plan.dependencies.items()},
            },
            extra={
                path: (file.source, file.helpers)
                for path, file in plan.dependencies.items()
            },
        )
        return SourceExport(directory, diff, metadata)


def plan_source(
    target: str | nn.Module,
    example_inputs: object = None,
    *,
    gpu: str | None = None,
    dtype: str | None = None,
    backend: str | None = None,
    mode: str | None = None,
    semantics: str | None = None,
    dynamic: bool | None = None,
    specialize: str | None = None,
    profile: Mapping[str, Any] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    rewrite_policy: str | None = None,
    objective: str | None = None,
    memory_budget_mb: float | None = None,
) -> SourcePlan:
    """Prepare a plan for a trusted Python model without writing artifacts."""
    from proofline.host.invocation import ModelCall

    from .capture import capture
    from .compilation import Options

    # A constructor may itself change files or configuration. Resolve the
    # workload and device before running arbitrary model code.
    call: ModelCall = ModelCall.resolve(target, example_inputs, dtype)
    options: Options = Options.resolve(
        gpu=gpu,
        dtype=call.dtype,
        backend=backend,
        mode=mode,
        semantics=semantics,
        dynamic=dynamic,
        specialize=specialize,
        profile=profile,
        atol=atol,
        rtol=rtol,
        rewrite_policy=rewrite_policy,
        objective=objective,
        memory_budget_mb=memory_budget_mb,
    )
    unit: Captured = capture(call)
    return SourcePlan.prepare(unit, options)


def export_source(
    target: str | nn.Module,
    example_inputs: object = None,
    *,
    output: Path | str | None = None,
    patch: Path | str | None = None,
    gpu: str | None = None,
    dtype: str | None = None,
    backend: str | None = None,
    mode: str | None = None,
    semantics: str | None = None,
    dynamic: bool | None = None,
    specialize: str | None = None,
    profile: Mapping[str, Any] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
    rewrite_policy: str | None = None,
    objective: str | None = None,
    memory_budget_mb: float | None = None,
) -> SourceExport:
    """Compile a trusted module, factory selector or @recipe into source and/or a diff.

    Use a selector including constructor arguments for self-contained replay.
    Keep checkpoints external and load them with the original state dictionary.
    The emitted scripts record validation and timing separately from generation.
    """
    if output is None and patch is None:
        raise ValueError(
            "Provide output (package directory) or patch (unified diff path)"
        )
    return plan_source(
        target,
        example_inputs,
        gpu=gpu,
        dtype=dtype,
        backend=backend,
        mode=mode,
        semantics=semantics,
        dynamic=dynamic,
        specialize=specialize,
        profile=profile,
        atol=atol,
        rtol=rtol,
        rewrite_policy=rewrite_policy,
        objective=objective,
        memory_budget_mb=memory_budget_mb,
    ).export(output, patch=patch)


def compile(
    model: nn.Module,
    example_inputs: object = None,
    *,
    target: str | None = None,
    dtype: str | None = None,
    backend: str | None = None,
    mode: str | None = None,
    semantics: str | None = None,
    dynamic: bool | None = None,
    specialize: str | None = None,
    profile: Mapping[str, Any] | None = None,
    rewrite_policy: str | None = None,
    objective: str | None = None,
    memory_budget_mb: float | None = None,
) -> nn.Module:
    """Apply the same regional rewrites to a live, source-backed PyTorch model.

    The returned module preserves the input module's parameter identities.
    Its forward methods are bound separately from the original module. Runtime
    shape and mode guards retain the original path outside the selected domain.
    """
    return plan_source(
        model,
        example_inputs,
        gpu=target,
        dtype=dtype,
        backend=backend,
        mode=mode,
        semantics=semantics,
        dynamic=dynamic,
        specialize=specialize,
        profile=profile,
        rewrite_policy=rewrite_policy,
        objective=objective,
        memory_budget_mb=memory_budget_mb,
    ).compile()
