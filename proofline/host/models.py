"""Resolve explicitly requested Python model factories and typed input specifications."""

from __future__ import annotations

import ast
import importlib
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeAlias

from proofline._compat import preserve_record_paths

if TYPE_CHECKING:
    from proofline.graph.meta_inputs import TensorInputs


def _split_spec_and_call(
    spec: str,
) -> tuple[str, str, tuple[Any, ...], dict[str, Any], str]:
    """Parse `'module_or_file:symbol'` or `'module_or_file:Symbol(arg1, k=v)'` safely via `ast.literal_eval`."""

    def _is_valid_rhs(rhs_txt: str) -> bool:
        if not rhs_txt:
            return False
        if "(" not in rhs_txt:
            return all(part.isidentifier() for part in rhs_txt.split("."))
        try:
            node = ast.parse(rhs_txt, mode="eval").body
        except SyntaxError:
            return False
        return isinstance(node, ast.Call)

    # Validate callable RHS before treating `x:` as a Windows drive-relative prefix (`x:C(s="foo.py:bar")` vs `D:rel.py:fn`)
    is_drive_colon = False
    if len(spec) > 2 and spec[0].isalpha() and spec[1] == ":":
        if spec[2] in ("\\", "/"):
            is_drive_colon = True
        elif not _is_valid_rhs(spec[2:].strip()):
            for j in range(2, len(spec)):
                if (
                    spec[j] == ":"
                    and not any(q in spec[2:j] for q in ('"', "'", "(", ")"))
                    and spec[:j].casefold().endswith(".py")
                ):
                    is_drive_colon = True
                    break
    start_idx = 2 if is_drive_colon else 0
    cand_indices = [i for i in range(start_idx, len(spec)) if spec[i] == ":"]
    if not cand_indices:
        raise ValueError(
            "model spec must be 'module:factory', 'file.py:factory', or 'file.py:Class(k=v)'"
        )

    split_idx = -1
    for i in cand_indices:
        if _is_valid_rhs(spec[i + 1 :].strip()):
            split_idx = i
            break
    if split_idx < 0:
        split_idx = cand_indices[-1]
    if split_idx <= 0:
        raise ValueError(
            "model spec must be 'module:factory', 'file.py:factory', or 'file.py:Class(k=v)'"
        )

    target = spec[:split_idx].strip()
    rhs = spec[split_idx + 1 :].strip()
    if not rhs:
        raise ValueError("model spec must include a symbol after ':'")

    if "(" not in rhs:
        return target, rhs, (), {}, rhs

    try:
        node = ast.parse(rhs, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"invalid model call expression {rhs!r}: {exc}") from exc
    if not isinstance(node, ast.Call):
        raise ValueError(  # noqa: TRY004 - the invalid input is a selector string
            f"model spec right-hand side must be a symbol or call, got {rhs!r}"
        )

    # Resolve dotted function/class name (e.g. `nn.Linear` or `MyModel`)
    parts: list[str] = []
    cur: ast.AST = node.func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        raise ValueError(f"unsupported callable expression in model spec: {rhs!r}")  # noqa: TRY004 - invalid selector
    parts.append(cur.id)
    sym_name = ".".join(reversed(parts))

    pos_args: list[Any] = []
    for arg in node.args:
        try:
            pos_args.append(ast.literal_eval(arg))
        except Exception as exc:
            raise ValueError(
                f"model spec positional args must be Python literals: {rhs!r}"
            ) from exc

    kw_args: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError(
                f"**kwargs unpacking is not supported in CLI model spec: {rhs!r}"
            )
        try:
            kw_args[kw.arg] = ast.literal_eval(kw.value)
        except Exception as exc:
            raise ValueError(
                f"model spec keyword arg {kw.arg!r} must be a Python literal: {rhs!r}"
            ) from exc

    display = rhs.replace(" ", "")
    return target, sym_name, tuple(pos_args), kw_args, display


def load_target(spec: str) -> object:
    """Return a factory or symbol from a trusted Python file or import path."""
    return _load_target_parts(*_split_spec_and_call(spec)[:4])


def load_source_file(target: str) -> ModuleType:
    """Run one file as a fresh module, without replacing an application's imports."""
    from importlib.machinery import ModuleSpec, SourceFileLoader
    from importlib.util import module_from_spec

    if not os.path.isfile(target):
        raise ValueError(f"cannot load module from file: {target!r} (file not found)")
    path: str = os.path.abspath(target)
    if path.endswith(".py") and Path(path).with_name("__init__.py").is_file():
        # A package file needs its actual parents for relative imports, even
        # for imports first executed during forward. Flat files retain their
        # traditional module name and import protocol below.
        from .project import ProjectModules

        try:
            return ProjectModules(Path(path).resolve()).entry()
        except (ImportError, SyntaxError, OSError, KeyError, SystemExit) as exc:
            raise ValueError(
                f"cannot load module from file {target!r}: {type(exc).__name__}: {exc}"
            ) from exc
    stem: str = os.path.splitext(os.path.basename(path))[0]
    name: str = stem
    suffix: int = 0
    while True:
        # SourceFileLoader also handles .PY on case-sensitive filesystems.
        loader: SourceFileLoader = SourceFileLoader(name, path)
        spec: ModuleSpec = ModuleSpec(
            name, loader, origin=path, is_package=loader.is_package(name)
        )
        spec.has_location = True
        if spec.submodule_search_locations is not None:
            spec.submodule_search_locations.append(os.path.dirname(path))
        module: ModuleType = module_from_spec(spec)
        # Decorators such as dataclass consult sys.modules during class
        # creation. An existing import or concurrent request owns its own slot.
        if sys.modules.setdefault(name, module) is module:
            break
        suffix += 1
        name = f"_proofline_{stem}_{suffix}"
    try:
        loader.exec_module(module)
    except (ImportError, SyntaxError, OSError, KeyError, SystemExit) as exc:
        raise ValueError(
            f"cannot load module from file {target!r}: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        # File targets are request-local, unlike ordinary package imports.
        if sys.modules.get(name) is module:
            del sys.modules[name]
    return module


def _load_target_parts(
    target: str, sym_name: str, pos_args: tuple[Any, ...], kw_args: dict[str, Any]
) -> object:
    """Load `'pkg.module:factory'`, `'path/to/file.py:factory'`, or `'file.py:Class(d=512)'` as a zero-arg callable."""
    m: ModuleType
    if target.casefold().endswith(".py"):
        m = load_source_file(target)
    else:
        try:
            m = importlib.import_module(target)
        except (ImportError, SyntaxError, OSError, KeyError, SystemExit) as exc:
            raise ValueError(
                f"cannot import module {target!r}: {type(exc).__name__}: {exc}"
            ) from exc

    obj: Any = m
    for attr in sym_name.split("."):
        try:
            obj = getattr(obj, attr)
        except AttributeError as exc:
            raise ValueError(
                f"symbol {sym_name!r} not found in {target!r}: {exc}"
            ) from exc
    if pos_args or kw_args:
        return lambda: obj(*pos_args, **kw_args)
    return obj


def instantiate_factory(
    factory: Callable[[], Any], *, meta_init: bool
) -> tuple[Any, bool]:
    """Return the instance and whether materialization still needs a real constructor."""
    if not meta_init:
        return factory(), False
    import torch

    try:
        with torch.device("meta"):
            return factory(), True
    except Exception:  # noqa: BLE001 - factories use arbitrary exceptions for unsupported meta execution
        # If both attempts fail, retain the meta exception as context.
        return factory(), False


def _instantiate_model(spec: str, *, meta_init: bool = True) -> tuple[str, Any]:
    from proofline.host.targets import resolve_target

    spec = resolve_target(spec, None).spec
    target, symbol, args, kwargs, display_name = _split_spec_and_call(spec)
    factory: Any = _load_target_parts(target, symbol, args, kwargs)
    if not callable(factory):
        raise ValueError(f"model target {spec!r} is not callable")  # noqa: TRY004 - invalid selector
    try:
        model, _ = instantiate_factory(factory, meta_init=meta_init)
        return display_name, model
    except (TypeError, ValueError) as exc:
        raise ValueError(f"failed to instantiate model {spec!r}: {exc}") from exc


_CLI_DTYPE_MAP = {
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp64": "float64",
    "float64": "float64",
    "long": "int64",
    "int64": "int64",
    "int": "int32",
    "int32": "int32",
    "int16": "int16",
    "int8": "int8",
    "uint8": "uint8",
    "bool": "bool",
    "complex64": "complex64",
    "c64": "complex64",
    "complex128": "complex128",
    "c128": "complex128",
}


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Parse input metadata without importing PyTorch or allocating tensor storage."""

    name: str | None
    shape: tuple[int, ...]
    dtype: str | None

    @classmethod
    def parse(cls, raw: str) -> TensorSpec:
        name: str | None = None
        if "=" in raw:
            keyword, raw = raw.split("=", 1)
            name = keyword.strip()
            if not name:
                raise ValueError(f"empty kwarg name in --input segment {raw!r}")
        dtype: str | None = None
        if ":" in raw:
            raw, tag = raw.rsplit(":", 1)
            token: str = tag.strip().lower()
            dtype = _CLI_DTYPE_MAP.get(token)
            if dtype is None:
                # Integer inputs and integer storage formats have distinct
                # semantics. Explicit PyTorch dtypes take precedence here.
                from proofline.hardware.formats import NumericFormat, format_spec

                fmt: NumericFormat | None = format_spec(token)
                if fmt is not None:
                    dtype = _CLI_DTYPE_MAP[fmt.trace_dtype]
            if dtype is None:
                raise ValueError(
                    f"unknown input tensor dtype {tag!r}; supported: {', '.join(sorted(_CLI_DTYPE_MAP))}"
                )
        shape: tuple[int, ...]
        try:
            shape = tuple(int(d.strip()) for d in raw.split(",") if d.strip())
        except ValueError as exc:
            raise ValueError(f"invalid --input shape {raw!r}: {exc}") from exc
        if not shape:
            raise ValueError(f"empty tensor shape in --input segment {raw!r}")
        if any(d < 0 for d in shape):
            raise ValueError(f"tensor shape dimensions must be >= 0, got {shape}")
        return cls(name, shape, dtype)


def parse_tensor_specs(raw: str) -> tuple[TensorSpec, ...]:
    parts: tuple[TensorSpec, ...] = tuple(
        TensorSpec.parse(seg.strip()) for seg in raw.split(";") if seg.strip()
    )
    if not parts:
        raise ValueError("--input cannot be empty")
    return parts


Control: TypeAlias = bool | int | float | str | None


@dataclass(frozen=True, slots=True)
class ControlSpec:
    name: str
    value: Control


InputSpec: TypeAlias = TensorSpec | ControlSpec


def parse_signature(raw: str) -> tuple[InputSpec, ...]:
    """Keep scalar control values distinct from one-dimensional tensor shapes."""
    if "@" not in raw:
        return parse_tensor_specs(raw)
    import json

    decoder: json.JSONDecoder = json.JSONDecoder()
    parts: list[InputSpec] = []
    remaining: str = raw
    while remaining:
        head, _, tail = remaining.partition(";")
        name, sep, token = head.partition("=")
        if sep and token.lstrip().startswith("@"):
            # Parse a full JSON scalar so a route name may itself contain ';'.
            body: str = remaining.partition("=")[2].lstrip()[1:].lstrip()
            name = name.strip()
            if not name:
                raise ValueError(f"empty kwarg name in --input segment {head!r}")
            try:
                value, end = decoder.raw_decode(body)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"--input {name}: expected a JSON scalar after @"
                ) from exc
            rest: str = body[end:].lstrip()
            if isinstance(value, (dict, list)) or (rest and not rest.startswith(";")):
                raise ValueError(f"--input {name}: expected a JSON scalar after @")
            parts.append(ControlSpec(name, value))
            remaining = rest[1:]
        else:
            if head.strip():
                parts.append(TensorSpec.parse(head.strip()))
            remaining = tail
    return tuple(parts)


def parse_input_spec(spec: str, default_dtype: str = "fp32") -> TensorInputs:
    """Turn bare, typed, positional, keyword or mixed signatures into PyTorch call inputs.

    An untyped single shape stays a tuple for legacy callers. For example:
    `1,256,512`, `1,32:long;attention_mask=1,32:bool`, `x=1,512;mask=1,512:bool`.
    """
    return call_inputs(parse_signature(spec), default_dtype)


def call_inputs(parts: tuple[InputSpec, ...], default_dtype: str) -> TensorInputs:
    """Materialize an already parsed signature after selecting the study precision."""
    if (
        len(parts) == 1
        and isinstance(parts[0], TensorSpec)
        and parts[0].name is None
        and parts[0].dtype is None
    ):
        return parts[0].shape

    import torch

    from proofline.graph.stage_checks import parse_dtype

    args: list[torch.Tensor] = []
    kwargs: dict[str, torch.Tensor | Control] = {}
    part: InputSpec
    for part in parts:
        if isinstance(part, ControlSpec):
            kwargs[part.name] = part.value
            continue
        dtype: torch.dtype = (
            getattr(torch, part.dtype) if part.dtype else parse_dtype(default_dtype)
        )
        tensor: torch.Tensor = torch.empty(part.shape, device="meta", dtype=dtype)
        if part.name is None:
            args.append(tensor)
        else:
            kwargs[part.name] = tensor
    if not args:
        return kwargs
    if kwargs:
        return tuple(args), kwargs
    return args[0] if len(args) == 1 else tuple(args)


preserve_record_paths("proofline.commands.models", TensorSpec)
