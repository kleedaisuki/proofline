"""One target resolver and analysis pipeline, shared by CLI and MCP transports."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from proofline._compat import preserve_record_paths
from proofline.host.targets import Target, resolve_target

if TYPE_CHECKING:
    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.devices import GPU, DeviceSelection

Report = dict[str, Any]
Kind = Literal["torch", "llm", "gguf", "onnx"]


@contextmanager
def _suppress_faketensor_logs() -> Generator[None, None, None]:
    """Keep PyTorch's temporary fake-tensor diagnostics out of structured results."""
    import logging

    logger: logging.Logger = logging.getLogger("torch._subclasses.fake_tensor")
    previous: bool = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = previous


def _parse_gpu_spec(spec: str | DeviceSelection) -> tuple[GPU, int]:
    from proofline.hardware.devices import parse_device_spec

    try:
        resolved: tuple[GPU, int] = parse_device_spec(spec)
        return resolved
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc


def _parse_single_gpu_spec(spec: str, *, command: str) -> GPU:
    gpu: GPU
    count: int
    gpu, count = _parse_gpu_spec(spec)
    if count != 1:
        raise ValueError(
            f"Multi-GPU spec {spec!r} (n_gpu={count}) is not supported by single-GPU {command}; "
            "pass a single GPU preset or use multi-GPU fit / plan --mode parallel|grpo."
        )
    return gpu


def _is_llm_like(target: str) -> bool:
    from proofline.serving.models import is_llm_like

    return bool(is_llm_like(target))


def _classify(spec: str) -> Kind:
    low: str = spec.strip().lower()
    if low.endswith(".onnx"):
        return "onnx"
    if low.endswith(".gguf"):
        return "gguf"
    return "llm" if _is_llm_like(spec) else "torch"


@dataclass(frozen=True, slots=True)
class CheckRequest:
    target: str
    gpu: str
    dtype: str
    input_spec: str | None
    prompt_len: int
    gen_len: int
    quant: str
    batch_size: int = 1
    online: bool = False
    formal_z3: bool = False
    advise: bool = False
    backward: bool = False

    def label(self, include_gpu: bool) -> str:
        return f"{self.target}@{self.gpu}" if include_gpu else self.target


@dataclass(frozen=True, slots=True)
class CheckResult:
    kind: Kind
    gpu: GPU
    report: Report
    advice: Report | None = None
    certificate: Report | None = None

    def peak_tflops(self, request: CheckRequest) -> float:
        """Use the generation format when the request describes a serving model."""
        peak: float
        if self.kind == "llm":
            from proofline.serving.quantization import LLMQuantSpec

            peak = (
                LLMQuantSpec(request.quant)
                .for_device(self.gpu)
                .tensor_core_flops(self.gpu)
            )
        else:
            peak = self.gpu.peak_flops(request.dtype)
        return peak / 1e12

    def payload(self, *, stages: bool = False) -> Report:
        hidden: set[str] = {"rec"} if stages else {"rec", "stages"}
        out: Report = {k: v for k, v in self.report.items() if k not in hidden}
        if self.advice is not None:
            out["prescriptions"] = self.advice.get("prescriptions", [])
            if self.advice.get("backward_summary") is not None:
                out["backward_summary"] = self.advice["backward_summary"]
        if self.certificate is not None:
            out["z3_certificate"] = self.certificate
        return out


def check(request: CheckRequest) -> CheckResult:
    target: Target = resolve_target(request.target, request.input_spec)
    kind: Kind = _classify(target.spec)
    if request.backward and not request.advise:
        raise ValueError("--backward on 'proofline check' requires --advise")
    if request.backward and kind != "torch":
        raise ValueError(
            "--backward on 'proofline check --advise' is only supported for PyTorch modules"
        )
    if request.formal_z3 and kind != "torch":
        raise ValueError("--formal-z3 is only supported for PyTorch modules")
    if request.advise and kind not in ("torch", "gguf"):
        raise ValueError(
            "--advise is only supported for PyTorch modules and .gguf files"
        )

    gpu: GPU = _parse_single_gpu_spec(request.gpu, command="proofline check/diff")
    report: Report
    advice: Report | None = None
    if kind == "onnx":
        from proofline.graph.onnx import analyze_onnx_file

        report = analyze_onnx_file(target.spec, gpu=gpu, dtype=request.dtype)
        report.pop("dag", None)
    elif kind == "gguf":
        from proofline.serving.gguf import analyze_gguf_generation

        report = analyze_gguf_generation(
            target.spec,
            gpu=gpu,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            batch_size=request.batch_size,
        )
        if request.advise:
            from proofline.compiler.advisor import advise_gguf_graph

            advice = advise_gguf_graph(
                target.spec,
                gpu=gpu,
                prompt_len=request.prompt_len,
                gen_len=request.gen_len,
                batch_size=request.batch_size,
            )
    elif kind == "llm":
        from proofline.serving.generation import analyze_llm_generation
        from proofline.serving.models import resolve_llm_config

        report = analyze_llm_generation(
            resolve_llm_config(target.spec, allow_hub=request.online),
            gpu=gpu,
            prompt_len=request.prompt_len,
            gen_len=request.gen_len,
            batch_size=request.batch_size,
            quant=request.quant,
        )
    else:
        return _check_module(request, target, gpu)
    return CheckResult(kind, gpu, report, advice)


def _check_module(request: CheckRequest, target: Target, gpu: GPU) -> CheckResult:
    from proofline.graph.autodiff_bounds import dag_from_torch_module
    from proofline.graph.ir import ComputeDAG
    from proofline.graph.stage_checks import check_dag
    from proofline.host.models import _instantiate_model, parse_input_spec

    if not target.inputs:
        raise ValueError(
            f"PyTorch target {target.spec!r} requires --input / input_spec (e.g. '1,256,512')"
        )
    inputs: TensorInputs = parse_input_spec(target.inputs, default_dtype=request.dtype)
    model: Any
    _, model = _instantiate_model(target.spec, meta_init=True)
    # A Python forward may mutate state or take a different branch every time.
    # The latency estimate and certificate must refer to the very same execution.
    dag: ComputeDAG = dag_from_torch_module(model, inputs, dtype=request.dtype, gpu=gpu)
    result, report = check_dag(dag, gpu, dtype=request.dtype)
    report["model"] = dag.name
    report["device"] = gpu.name
    report["input_spec"] = target.inputs
    if not result.complete:
        # Keep prefix diagnostics exportable. Planning or certification would
        # otherwise present properties of a prefix as properties of the model.
        return CheckResult("torch", gpu, report)

    advice: Report | None = None
    certificate: Report | None = None
    if request.advise:
        from proofline.compiler.advisor import advise_checked

        advice = advise_checked(
            dag,
            result,
            model,
            inputs,
            gpu,
            request.dtype,
            include_backward=request.backward,
        )
    if request.formal_z3:
        from proofline.graph.formal_prover import prove_lower_bound_z3

        certificate = prove_lower_bound_z3(dag, gpu, phase="forward")
    return CheckResult("torch", gpu, report, advice, certificate)


@dataclass(frozen=True, slots=True)
class Comparison:
    report: Report
    candidate: CheckResult


def diff(
    a: CheckRequest,
    b: CheckRequest,
    *,
    max_regression_pct: float | None,
    include_gpu: bool,
) -> Comparison:
    from proofline.presentation.reporting import diff_reports

    baseline: CheckResult = check(a)
    candidate: CheckResult = check(b)
    report: Report = diff_reports(
        baseline.report,
        candidate.report,
        label_a=a.label(include_gpu),
        label_b=b.label(include_gpu),
        max_regression_pct=max_regression_pct,
    )
    return Comparison(report, candidate)


preserve_record_paths(
    "proofline.commands.application", CheckRequest, CheckResult, Comparison
)
