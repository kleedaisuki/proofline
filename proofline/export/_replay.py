"""Compare an exported module with an original checkout; run from the project root."""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils._pytree import tree_flatten, tree_map

Call = tuple[tuple[Any, ...], dict[str, Any]]
Report = dict[str, Any]


class _Checkout:
    """Isolate local imports even for absolute names loaded lazily in forward."""

    def __init__(
        self,
        path: Path,
        label: str,
        *,
        artifact: bool = False,
        framework: str | None = None,
    ) -> None:
        self.framework: str | None = framework
        self.path: Path = path.resolve()
        self.root: Path = self.path.parent
        self.name: str = f"_replay_{label}"
        if not artifact:
            while (
                self.root / "__init__.py"
            ).is_file() and self.root != self.root.parent:
                self.root = self.root.parent
        self.local: set[str] = {self.name}
        for entry in self.root.iterdir():
            if entry.suffix == ".py" or (entry / "__init__.py").is_file():
                self.local.add(entry.stem)
        self.modules: dict[str, ModuleType] = {}

    def _detach(self) -> dict[str, ModuleType]:
        return {
            name: sys.modules.pop(name)
            for name in tuple(sys.modules)
            if name.partition(".")[0] in self.local
        }

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        # Standalone replay runs both checkouts serially. Restore their module
        # objects on every call, keeping import bookkeeping outside timings.
        if self.framework:
            yield
            return
        saved: dict[str, ModuleType] = self._detach()
        sys.modules.update(self.modules)
        sys.path.insert(0, str(self.root))
        try:
            yield
        finally:
            sys.path.remove(str(self.root))
            self.modules = self._detach()
            sys.modules.update(saved)

    def load(self) -> ModuleType:
        if self.framework:
            return importlib.import_module(self.framework)
        parts: tuple[str, ...] = self.path.relative_to(self.root).with_suffix("").parts
        if len(parts) > 1:
            qualified: tuple[str, ...] = (
                parts[:-1] if parts[-1] == "__init__" else parts
            )
            return importlib.import_module(".".join(qualified))
        # Flat siblings may import this entry during its own initialization.
        # Use the same module identity on both sides of that import cycle.
        stem: str = self.path.stem
        name: str = stem if stem.isidentifier() and stem != "__init__" else self.name
        spec = importlib.util.spec_from_file_location(name, self.path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {self.path}")
        module: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def revisions(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for module in self.modules.values():
            path: str | None = getattr(module, "__file__", None)
            if path and Path(path).is_relative_to(self.root) and Path(path).is_file():
                result[Path(path).relative_to(self.root).as_posix()] = _identity(
                    Path(path)
                )
        return result


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _instantiate(
    checkout: _Checkout, config: Report, args: argparse.Namespace
) -> nn.Module:
    _seed(args.seed)
    factory: Any = checkout.load()
    for name in (args.factory or config["symbol"]).split("."):
        factory = getattr(factory, name)
    positional, named = ast.literal_eval(
        args.constructor or config.get("constructor") or "((), {})"
    )
    model: nn.Module = factory(*positional, **named)
    model.train(config["mode"] == "training")
    return model


def _dtype(name: str) -> torch.dtype:
    aliases: dict[str, str] = {
        "bf16": "bfloat16",
        "fp32": "float32",
        "fp64": "float64",
        "fp16": "float16",
    }
    dtype: torch.dtype = getattr(torch, aliases.get(name, name))
    return dtype


def _inputs(config: Report, args: argparse.Namespace) -> Call:
    if args.inputs:
        data: Any = torch.load(args.inputs, map_location=args.device, weights_only=True)
        if isinstance(data, dict):
            if "args" in data and "kwargs" in data:
                return tuple(data["args"]), data["kwargs"]
            return (), data
        return tuple(data) if isinstance(data, (tuple, list)) else (data,), {}
    positional: list[Any] = []
    named: dict[str, Any] = {}
    _seed(args.seed)
    for item in config["inputs"]:
        value: Any
        if "value" in item:
            value = item["value"]
        elif "float" in item:
            value = float(item["float"])
        else:
            dtype: torch.dtype = _dtype(item["dtype"])
            make = (
                torch.randn
                if dtype.is_floating_point or dtype.is_complex
                else torch.zeros
            )
            value = make(item["shape"], dtype=dtype, device=args.device)
            if dtype.is_floating_point or dtype.is_complex:
                value.requires_grad_(
                    item.get("requires_grad", config["mode"] == "training")
                )
        if item["name"] is None:
            positional.append(value)
        else:
            named[item["name"]] = value
    return tuple(positional), named


def _aliases(values: Any) -> list[int]:
    # Compare equivalence classes rather than process-specific storage addresses.
    ids: dict[int, int] = {}
    aliases: list[int] = []
    for value in tree_flatten(values)[0]:
        if isinstance(value, Tensor) and value.layout == torch.strided:
            storage: int = value.untyped_storage()._cdata
            aliases.append(ids.setdefault(storage, len(ids)))
    return aliases


def _run(model: nn.Module, inputs: Call) -> Any:
    positional, named = inputs
    result: Any = model(*positional, **named)
    if model.training:
        leaves: list[Tensor] = [
            x
            for x in tree_flatten(result)[0]
            if isinstance(x, Tensor) and x.requires_grad
        ]
        if leaves:
            # Exercise each output with an independent, reproducible cotangent.
            torch.autograd.backward(
                leaves,
                [torch.randn(x.shape, dtype=x.dtype, device=x.device) for x in leaves],
            )
    return result


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(model: nn.Module, inputs: Call, device: torch.device) -> tuple[Any, float]:
    model.zero_grad(set_to_none=True)
    for tensor in tree_flatten(inputs)[0]:
        if isinstance(tensor, Tensor):
            tensor.grad = None
    _synchronize(device)
    start: int = time.perf_counter_ns()
    result: Any = _run(model, inputs)
    _synchronize(device)
    return result, (time.perf_counter_ns() - start) / 1000


def _trial(
    model: nn.Module, inputs: Call, args: argparse.Namespace
) -> tuple[Report, float]:
    call: Call = copy.deepcopy(inputs)
    _seed(args.seed)
    output, first = _timed(model, call, args.device)
    parameters: dict[str, nn.Parameter] = dict(
        model.named_parameters(remove_duplicate=False)
    )
    report: Report = {
        "outputs": output,
        "inputs": call,
        "input_output_aliases": _aliases((call, output)),
        "parameter_aliases": _aliases(parameters),
    }
    if model.training:
        report["parameter_grads"] = {name: p.grad for name, p in parameters.items()}
        report["input_grads"] = tree_map(
            lambda x: x.grad if isinstance(x, Tensor) else None, call
        )
        if parameters:
            torch.optim.SGD(model.parameters(), lr=1e-3).step()
        positional, named = copy.deepcopy(inputs)
        report["next_outputs"] = model(*positional, **named)
    report["state"] = model.state_dict()
    report["buffers"] = dict(model.named_buffers())
    report["cpu_rng"] = torch.get_rng_state()
    if args.device.type == "cuda":
        report["device_rng"] = torch.cuda.get_rng_state(args.device)
    report["python_rng"] = random.getstate()
    return report, first


def _compare(
    reference: Report, candidate: Report, atol: float, rtol: float
) -> dict[str, float]:
    errors: dict[str, float] = {}
    for key, expected in reference.items():
        actual: Any = candidate[key]
        left, ls = tree_flatten(expected)
        right, rs = tree_flatten(actual)
        if ls != rs:
            raise AssertionError(f"{key} structures differ: {ls} versus {rs}")
        error: float = 0.0
        for index, (x, y) in enumerate(zip(left, right, strict=True)):
            if isinstance(x, Tensor):
                if isinstance(y, Tensor) and x.requires_grad != y.requires_grad:
                    raise AssertionError(f"{key}[{index}] requires_grad differs")
                exact: bool = not (x.is_floating_point() or x.is_complex())
                torch.testing.assert_close(
                    y,
                    x,
                    rtol=0 if exact else rtol,
                    atol=0 if exact else atol,
                    equal_nan=True,
                    msg=f"{key}[{index}]: {{}}".format,
                )
                if x.numel() and not exact:
                    delta: Tensor = (x.detach() - y.detach()).abs()
                    error = max(error, float(delta.nan_to_num().max()))
            elif type(x) is not type(y) or (
                x != y
                and not (isinstance(x, float) and math.isnan(x) and math.isnan(y))
            ):
                raise AssertionError(f"{key}[{index}] differs: {x!r} versus {y!r}")
        errors[key] = error
    return errors


def _variant_counts(stats: Report) -> dict[tuple[str, str, str], int]:
    counts: dict[tuple[str, str, str], int] = {}
    for module_name, sites in stats.items():
        if not isinstance(sites, dict):
            continue
        for site_name, entry in sites.items():
            if not isinstance(entry, dict):
                continue
            raw_counts: Any = entry.get("counts")
            if not isinstance(raw_counts, dict):
                continue
            for path, hits in raw_counts.items():
                if not isinstance(path, str) or path.startswith("reference:"):
                    continue
                if not isinstance(hits, int) or hits <= 0:
                    continue
                parts: list[str] = path.split(":")
                variant: str = (
                    f"{parts[0]}:{parts[2]}"
                    if len(parts) == 3 and parts[1] in {"admit", "hot"}
                    else path
                )
                key: tuple[str, str, str] = (module_name, site_name, variant)
                counts[key] = counts.get(key, 0) + hits
    return counts


def _variant_delta(
    before: dict[tuple[str, str, str], int],
    after: dict[tuple[str, str, str], int],
) -> set[tuple[str, str, str]]:
    return {key for key, hits in after.items() if hits > before.get(key, 0)}


def _snapshot_model(model: nn.Module) -> tuple[dict[str, Tensor], list[tuple[Tensor, Tensor]]]:
    state: dict[str, Tensor] = {
        name: tensor.detach().clone() for name, tensor in model.state_dict().items()
    }
    buffers: list[tuple[Tensor, Tensor]] = [
        (buf, buf.detach().clone()) for _, buf in model.named_buffers()
    ]
    return state, buffers


def _restore_model(
    model: nn.Module, snapshot: tuple[dict[str, Tensor], list[tuple[Tensor, Tensor]]]
) -> None:
    state, buffers = snapshot
    with torch.no_grad():
        model.load_state_dict(state, strict=True)
        for buf, saved in buffers:
            buf.copy_(saved)


def _merge_errors(target: dict[str, float], update: dict[str, float]) -> None:
    for key, value in update.items():
        target[key] = max(target.get(key, value), value)


def _validate_variants(
    models: list[nn.Module],
    checkouts: list[_Checkout],
    inputs: Call,
    args: argparse.Namespace,
    atol: float,
    rtol: float,
    seed: int,
    pending: set[tuple[str, str, str]],
) -> tuple[dict[str, float], set[tuple[str, str, str]]]:
    snapshots = [_snapshot_model(models[0]), _snapshot_model(models[1])]
    cpu_rng: Tensor = torch.get_rng_state()
    py_rng: Any = random.getstate()
    dev_rng: Tensor | None = (
        torch.cuda.get_rng_state(args.device) if args.device.type == "cuda" else None
    )
    saved_seed: int = args.seed
    args.seed = seed
    try:
        with checkouts[0].active():
            baseline, _ = _trial(models[0], inputs, args)
        with checkouts[1].active():
            before_counts: dict[tuple[str, str, str], int] = _variant_counts(
                _dispatch_stats(checkouts[1])
            )
            proposed, _ = _trial(models[1], inputs, args)
            after_counts: dict[tuple[str, str, str], int] = _variant_counts(
                _dispatch_stats(checkouts[1])
            )
        executed: set[tuple[str, str, str]] = _variant_delta(
            before_counts, after_counts
        )
        missing: set[tuple[str, str, str]] = pending - executed
        if missing:
            raise RuntimeError(
                f"Failed to replay dispatched variant(s) for validation: {sorted(missing)}"
            )
        errors: dict[str, float] = _compare(baseline, proposed, atol, rtol)
        return errors, executed
    finally:
        args.seed = saved_seed
        _restore_model(models[0], snapshots[0])
        _restore_model(models[1], snapshots[1])
        torch.set_rng_state(cpu_rng)
        random.setstate(py_rng)
        if dev_rng is not None:
            torch.cuda.set_rng_state(dev_rng, args.device)


def _measure(
    models: list[nn.Module],
    checkouts: list[_Checkout],
    inputs: Call,
    args: argparse.Namespace,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    validated_variants: set[tuple[str, str, str]] | None = None,
    max_abs_error: dict[str, float] | None = None,
) -> Report:
    if args.warmup < 0 or args.rounds < 1:
        raise ValueError("Use a nonnegative warmup and at least one measured round")
    checked: set[tuple[str, str, str]] = (
        validated_variants if validated_variants is not None else set()
    )
    samples: list[list[float]] = [[], []]
    peak: dict[str, int] = {}
    for index in range(args.warmup + args.rounds):
        # Alternate order to distribute scheduling and thermal drift.
        for side in (index % 2, 1 - index % 2):
            call: Call = copy.deepcopy(inputs)
            _seed(args.seed + index)
            if args.device.type == "cuda":
                models[side].zero_grad(set_to_none=True)
                initial: int = torch.cuda.memory_allocated(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
            with checkouts[side].active():
                output, elapsed = _timed(models[side], call, args.device)
            del output
            if args.device.type == "cuda" and index >= args.warmup:
                label: str = ("reference", "candidate")[side]
                peak[label] = max(
                    peak.get(label, 0),
                    torch.cuda.max_memory_allocated(args.device) - initial,
                )
            if index >= args.warmup:
                samples[side].append(elapsed)
            if side == 1:
                current: set[tuple[str, str, str]] = set(
                    _variant_counts(_dispatch_stats(checkouts[1]))
                )
                unvalidated: set[tuple[str, str, str]] = current - checked
                if unvalidated:
                    val_errors, executed = _validate_variants(
                        models,
                        checkouts,
                        inputs,
                        args,
                        atol,
                        rtol,
                        args.seed + index,
                        unvalidated,
                    )
                    if max_abs_error is not None:
                        _merge_errors(max_abs_error, val_errors)
                    checked.update(executed)
    return {
        "peak_extra_allocated_bytes": peak or None,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "reference_us": statistics.median(samples[0]),
        "candidate_us": statistics.median(samples[1]),
        "paired_speedup": statistics.median(
            a / b for a, b in zip(*samples, strict=True)
        ),
        "samples_us": {"reference": samples[0], "candidate": samples[1]},
    }


def _identity(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_file(config: Report, override: Path | None) -> Path:
    source: Path = Path(config["source"])
    if override is not None:
        path: Path = override / source if override.is_dir() else override
    else:
        # A patch records a checkout-relative name, even when the command
        # ran inside a subproject. Only auto-select an ancestor's copy when
        # it is the captured revision, and stay inside the current checkout.
        cwd: Path = Path.cwd()
        path = cwd / source
        revision: str | None = config.get("source_sha256")
        if revision is not None:
            for root in (cwd, *cwd.parents):
                candidate: Path = root / source
                if candidate.is_file() and _identity(candidate) == revision:
                    return candidate
                if (root / ".git").exists():
                    break
    if not path.is_file():
        raise FileNotFoundError(
            f"Original source {path} not found. Pass --original CHECKOUT or --original FILE."
        )
    return path


def _dispatch_stats(checkout: _Checkout) -> Report:
    counters: Report = {}
    for module in checkout.modules.values():
        if isinstance(module, ModuleType):
            stats: Any = vars(module).get("proofline_dispatch_stats")
            if callable(stats):
                counters[module.__name__] = stats()
    return counters


def _replay(
    config: Report, folder: Path, args: argparse.Namespace, benchmark: bool
) -> Report:
    original: Path
    framework: str | None = config.get("framework_import")
    if framework:
        original = Path(str(importlib.import_module(framework).__file__))
    else:
        original = _reference_file(config, args.original)
    if args.candidate is None and not config.get("package", True):
        raise ValueError(
            "For patch-only replay, pass --candidate PATH to a patched checkout"
        )
    candidate: Path = args.candidate or folder / "__init__.py"
    if candidate.is_dir():
        candidate = candidate / config["source"]
    if not candidate.is_file():
        raise FileNotFoundError(
            "Pass --candidate PATH pointing to the patched file or checkout"
        )
    checkouts: list[_Checkout] = [
        _Checkout(original, "original", framework=framework),
        _Checkout(candidate, "candidate", artifact=args.candidate is None),
    ]
    models: list[nn.Module] = []
    state: Any = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint
        else None
    )
    for checkout in checkouts:
        with checkout.active():
            model: nn.Module = _instantiate(checkout, config, args)
            if not models and args.checkpoint is None:
                state = model.state_dict()
            try:
                model.load_state_dict(state, strict=True)
            except (TypeError, RuntimeError) as error:
                raise RuntimeError(
                    f"Loading {args.checkpoint or 'reference state'} into {checkout.path}: {error}"
                ) from error
            model.to(
                device=args.device,
                dtype=_dtype(str(config.get("trace_dtype", config["dtype"]))),
            )
            models.append(model)
    call: Call = _inputs(config, args)
    atol: float = config["atol"] if args.atol is None else args.atol
    rtol: float = config["rtol"] if args.rtol is None else args.rtol
    training: bool = models[0].training
    # Training does not imply differentiating raw data. In particular, making
    # an in-place preprocessing input a differentiable leaf changes legality.
    tensors: list[Tensor] = [x for x in tree_flatten(call)[0] if isinstance(x, Tensor)]
    if args.input_grad is not None:
        for tensor in tensors:
            if tensor.is_floating_point() or tensor.is_complex():
                tensor.requires_grad_(args.input_grad)
    emitted: bool = args.candidate is None
    entry: Path = (
        folder / config["entry"] if emitted and config.get("entry") else candidate
    )
    result: Report = {
        "source_sha256": _identity(original),
        "candidate_sha256": _identity(entry),
        "manifest_sha256": _identity(folder / "optimization.json"),
        "inputs_sha256": _identity(args.inputs) if args.inputs else None,
        "checkpoint_sha256": _identity(args.checkpoint) if args.checkpoint else None,
        "device": str(args.device),
        "device_name": torch.cuda.get_device_name(args.device)
        if args.device.type == "cuda"
        else None,
        "dtype": config["dtype"],
        "execution_dtype": config.get("trace_dtype", config["dtype"]),
        "plan_id": config.get("plan_id"),
        "factory": args.factory or config["symbol"],
        "constructor": args.constructor or config.get("constructor") or "((), {})",
        "mode": config["mode"],
        "seed": args.seed,
        "torch_version": str(torch.__version__),
        "atol": atol,
        "rtol": rtol,
        "inputs": "provided" if args.inputs else "synthetic",
        "input_requires_grad": [tensor.requires_grad for tensor in tensors],
        "checkpoint": "provided" if args.checkpoint else "seeded",
    }
    with torch.set_grad_enabled(training):
        with checkouts[0].active():
            if benchmark and args.compiled_baseline:
                models[0].compile()
            baseline, first_a = _trial(models[0], call, args)
        with checkouts[1].active():
            before_counts: dict[tuple[str, str, str], int] = _variant_counts(
                _dispatch_stats(checkouts[1])
            )
            proposed, first_b = _trial(models[1], call, args)
            after_counts: dict[tuple[str, str, str], int] = _variant_counts(
                _dispatch_stats(checkouts[1])
            )
        result["max_abs_error"] = _compare(baseline, proposed, atol, rtol)
        validated_variants: set[tuple[str, str, str]] = _variant_delta(
            before_counts, after_counts
        )
        result["backward_executed"] = training and any(
            isinstance(x, Tensor) and x.requires_grad
            for x in tree_flatten(baseline["outputs"])[0]
        )
        result["validated"] = True
        del baseline, proposed
        if benchmark:
            result["reference"] = "torch.compile" if args.compiled_baseline else "eager"
            result["scope"] = (
                "forward_backward" if result["backward_executed"] else "forward"
            )
            result["first_call_us"] = {"reference": first_a, "candidate": first_b}
            result["measured"] = _measure(
                models,
                checkouts,
                call,
                args,
                atol=atol,
                rtol=rtol,
                validated_variants=validated_variants,
                max_abs_error=result["max_abs_error"],
            )
        result["validated_variants"] = sorted(
            f"{module}:{site}:{variant}"
            for module, site, variant in validated_variants
        )
    result["dispatch"] = _dispatch_stats(checkouts[1])
    result["reference_modules"] = checkouts[0].revisions()
    result["candidate_modules"] = checkouts[1].revisions()
    return result


def main(benchmark: bool = False) -> None:
    folder: Path = Path(__file__).resolve().parent
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original",
        type=Path,
        help="Reference checkout or file (default: locate within this checkout)",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Patched checkout or file; default: exported package",
    )
    parser.add_argument("--checkpoint", type=Path, help="PyTorch state_dict file")
    parser.add_argument(
        "--inputs",
        type=Path,
        help="torch.save of a tensor, args, kwargs, or {args, kwargs}",
    )
    parser.add_argument(
        "--input-grad",
        action=argparse.BooleanOptionalAction,
        help="Override requires_grad for floating and complex inputs; defaults to saved flags or the captured signature",
    )
    parser.add_argument("--factory", help="Override the dotted callable name")
    parser.add_argument("--constructor", help="Python literal (args, kwargs)")
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument(
        "--output", type=Path, help="Save JSON separately from optimization.json"
    )
    if benchmark:
        parser.add_argument(
            "--compiled-baseline",
            action="store_true",
            help="Compile reference in place with torch.compile",
        )
        parser.add_argument("--warmup", type=int, default=5)
        parser.add_argument("--rounds", type=int, default=20)
    args: argparse.Namespace = parser.parse_args()
    config: Report = json.loads(
        (folder / "optimization.json").read_text(encoding="utf-8")
    )
    with contextlib.redirect_stdout(sys.stderr):
        result: Report = _replay(config, folder, args, benchmark)
    text: str = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
