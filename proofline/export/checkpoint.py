"""Adapt a pure, sequential training region to native activation planning.

Model only storage retained for backward, measured on meta tensors. The
allocator's temporary peak, parameters and optimizer slots are separate costs.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from proofline._native import checkpoints
from proofline.graph.autodiff_bounds import trace_torch_module
from proofline.graph.bounds import compile_dag
from proofline.graph.meta_inputs import cast_module_for_meta
from proofline.graph.stage_checks import parse_dtype
from proofline.graph.trace import PartialTrace
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.host.source import forwards

from .rewrites import RewriteResult, _helpers


@dataclass(frozen=True)
class _Chain:
    modules: tuple[nn.Module, ...]
    calls: tuple[ast.Call, ...]
    loop: ast.For | None


def _chain(method: ast.FunctionDef, model: nn.Module) -> _Chain | None:
    params: list[ast.arg] = method.args.posonlyargs + method.args.args
    if len(params) != 2:
        return None
    owner: str = params[0].arg
    variable: str = params[1].arg
    statements: list[ast.stmt] = method.body[
        int(ast.get_docstring(method) is not None) :
    ]
    if not statements or not isinstance(statements[-1], ast.Return):
        return None

    def member(node: ast.expr) -> nn.Module | None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == owner
        ):
            return model._modules.get(node.attr)
        return None

    def unary(value: ast.expr | None) -> ast.Call | None:
        if isinstance(value, ast.Call) and not value.keywords and len(value.args) == 1:
            arg: ast.expr = value.args[0]
            if isinstance(arg, ast.Name) and arg.id == variable:
                return value
        return None

    def assign(node: ast.stmt) -> ast.Call | None:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            dest: ast.expr = node.targets[0]
            if isinstance(dest, ast.Name) and dest.id == variable:
                return unary(node.value)
        return None

    returned: ast.expr | None = statements[-1].value
    final_input: bool = isinstance(returned, ast.Name) and returned.id == variable
    if len(statements) == 2 and isinstance(statements[0], ast.For) and final_input:
        loop: ast.For = statements[0]
        if len(loop.body) != 1 or loop.orelse or not isinstance(loop.target, ast.Name):
            return None
        stack: nn.Module | None = member(loop.iter)
        call: ast.Call | None = assign(loop.body[0])
        if (
            isinstance(stack, (nn.Sequential, nn.ModuleList))
            and type(stack) in {nn.ModuleList, nn.Sequential}
            and call is not None
            and isinstance(call.func, ast.Name)
            and call.func.id == loop.target.id
        ):
            return _Chain(tuple(stack), (call,), loop)
        return None
    calls: list[ast.Call] = []
    blocks: list[nn.Module] = []
    for statement in statements:
        if isinstance(statement, ast.Return) and final_input:
            continue
        direct: ast.Call | None = (
            unary(statement.value)
            if isinstance(statement, ast.Return)
            else assign(statement)
        )
        if direct is None:
            return None
        block: nn.Module | None = member(direct.func)
        if block is None:
            return None
        calls.append(direct)
        blocks.append(block)
    return _Chain(tuple(blocks), tuple(calls), None) if blocks else None


# Modules on this list have no running-state update in the admitted mode.
_LEAVES: frozenset[type[nn.Module]] = frozenset(
    {
        nn.Linear,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ReLU,
        nn.ReLU6,
        nn.GELU,
        nn.SiLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softmax,
        nn.LeakyReLU,
        nn.ELU,
        nn.Dropout,
        nn.Dropout1d,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.Flatten,
        nn.Identity,
        nn.Sequential,
        nn.ModuleList,
    }
)
_PURE: frozenset[str] = frozenset(
    {
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "tanh",
        "softmax",
        "matmul",
        "mm",
        "sin",
        "cos",
        "mean",
        "sum",
        "square",
        "sqrt",
        "rsqrt",
        "transpose",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "flatten",
        "dropout",
    }
)


def _replayable(module: nn.Module) -> bool:
    """Reject mutable forwards before invoking anything, even on proxy tensors."""
    for child in module.modules():
        if child._buffers or vars(child).get("inplace") or "forward" in vars(child):
            return False
        if any(
            getattr(child, f"_{name}_hooks", None)
            for name in ("forward", "forward_pre", "backward", "backward_pre")
        ):
            return False
        if type(child) in _LEAVES:
            continue
        try:
            source: str = textwrap.dedent(inspect.getsource(type(child).forward))
        except (OSError, TypeError):
            return False
        node: ast.stmt = ast.parse(source).body[0]
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            return False
        owner: str = (node.args.posonlyargs + node.args.args)[0].arg
        for statement in node.body:
            if not isinstance(statement, (ast.Assign, ast.Return)):
                return False
            if isinstance(statement, ast.Assign) and any(
                not isinstance(t, ast.Name) for t in statement.targets
            ):
                return False
            for op in ast.walk(statement):
                if isinstance(op, ast.Call):
                    if not isinstance(op.func, ast.Attribute):
                        return False
                    rooted: bool = (
                        isinstance(op.func.value, ast.Name)
                        and op.func.value.id == owner
                    )
                    if rooted and op.func.attr not in child._modules:
                        return False
                    if not rooted and op.func.attr not in _PURE:
                        return False
                    if any(k.arg in ("inplace", "out") for k in op.keywords):
                        return False
                elif isinstance(
                    op, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Lambda)
                ):
                    return False
    return True


@dataclass(frozen=True, slots=True)
class _Block:
    saved: frozenset[torch.UntypedStorage]
    retained: torch.UntypedStorage
    seconds: float
    shape: tuple[int, ...]


def _measure(
    chain: _Chain, sample: torch.Tensor, dtype: str, target: str | GPU
) -> tuple[list[checkpoints.Block], list[_Block], int]:
    """Capture saved-storage identity and estimate recompute time on the same input."""
    gpu: GPU = parse_device_spec(target)[0]
    precision: torch.dtype = parse_dtype(dtype)
    x: torch.Tensor = torch.empty(
        sample.shape, device="meta", dtype=precision, requires_grad=True
    )
    records: list[_Block] = []
    saved: list[torch.UntypedStorage] = []
    overhead: dict[tuple[int, tuple[int, ...]], float] = {}

    def record(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor.untyped_storage())
        # Returning the original introduces a grad_fn → saved tensor cycle.
        return tensor.detach()

    with torch.enable_grad(), torch.random.fork_rng(devices=[]):
        for module in chain.modules:
            meta: nn.Module = cast_module_for_meta(module, precision, training=True)
            params: set[torch.UntypedStorage] = {
                p.untyped_storage() for p in meta.parameters()
            }
            shape: tuple[int, ...] = tuple(x.shape)
            key: tuple[int, tuple[int, ...]] = id(module), shape
            if key not in overhead:
                trace = trace_torch_module(
                    module,
                    shape,
                    dtype=dtype,
                    gpu=gpu,
                    input_requires_grad=True,
                    eval_mode=False,
                    enable_grad=True,
                )
                if isinstance(trace, PartialTrace):
                    raise ValueError(f"Incomplete block cost: {trace.error}")
                overhead[key] = compile_dag(trace).estimate(gpu, "forward").stages
            saved.clear()
            with torch.autograd.graph.saved_tensors_hooks(
                record, lambda tensor: tensor
            ):
                y: torch.Tensor = meta(x)
            if not isinstance(y, torch.Tensor):
                raise TypeError("Block must produce a single tensor")
            records.append(
                _Block(
                    frozenset(saved).difference(params),
                    x.untyped_storage(),
                    overhead[key],
                    shape,
                )
            )
            x = y
    # Charge cross-block aliases once, conservatively retaining them when either
    # consumer can require that storage. Block choices are then independent.
    seen: set[torch.UntypedStorage] = set()
    shared: set[torch.UntypedStorage] = set()
    for block in records:
        required: set[torch.UntypedStorage] = {*block.saved, block.retained}
        shared.update(seen & required)
        seen.update(required)
    facts: list[checkpoints.Block] = [
        checkpoints.Block(
            sum(s.nbytes() for s in block.saved - shared),
            0 if block.retained in shared else block.retained.nbytes(),
            block.seconds,
            True,
        )
        for block in records
    ]
    return facts, records, sum(s.nbytes() for s in shared)


_HELPER: str = """def _pl_checkpoint(
    block: _pl_torch.nn.Module,
    value: _pl_torch.Tensor,
    position: int,
    contracts: tuple[tuple[tuple[int, ...], str, tuple[str, ...]] | None, ...] = (
_CONTRACTS_
    ),
) -> _pl_torch.Tensor:
    import torch

    if (_pl_execution_mode() or position >= len(contracts) or not block.training or not torch.is_grad_enabled()
            or type(value) is not torch.Tensor):
        return block(value)
    contract = contracts[position]
    if contract is None:
        return block(value)
    shape, dtype, signature = contract
    if tuple(value.shape) != shape or str(value.dtype) != dtype:
        return block(value)
    layers: tuple[torch.nn.Module, ...] = tuple(block.modules())
    if tuple(type(m).__qualname__ for m in layers) != signature:
        return block(value)
    registry = torch.nn.modules.module
    for hooks in ('forward_hooks', 'forward_pre_hooks', 'backward_hooks', 'backward_pre_hooks'):
        if (getattr(registry, '_global_' + hooks, None)
                or any(getattr(m, '_' + hooks, None) for m in layers)):
            return block(value)
    if any(m._buffers or vars(m).get('inplace') or 'forward' in vars(m) for m in layers):
        return block(value)
    from torch.utils.checkpoint import checkpoint
    return checkpoint(block, value, use_reentrant=False, preserve_rng_state=True)


"""


def checkpoint_source(
    source: str,
    name: str,
    model: nn.Module,
    examples: tuple[torch.Tensor | None, ...],
    *,
    target: str | GPU,
    dtype: str,
    memory_budget_mb: float | None,
    objective: str,
) -> RewriteResult:
    tree: ast.Module = ast.parse(source)
    entries: list[ast.FunctionDef] = forwards(tree).get(name, [])
    row: dict[str, Any] = {
        "kind": "activation_checkpoint",
        "line": entries[0].lineno if entries else 1,
        "status": "skipped",
        "reason": "requires a unary sequential block chain",
        "scope": name,
        "objective": objective,
        "memory_budget_mb": memory_budget_mb,
        "basis": "meta_autograd_saved_storage_and_estimated_forward_stages",
    }

    def skip(reason: str) -> RewriteResult:
        row["reason"] = reason
        return RewriteResult(source, {}, [row])

    chain: _Chain | None = _chain(entries[0], model) if len(entries) == 1 else None
    if chain is None or not chain.modules:
        return skip(row["reason"])
    if any("#" in (ast.get_source_segment(source, call) or "") for call in chain.calls):
        return skip("preserve comments within a multiline call")
    if (
        not examples
        or not isinstance(examples[0], torch.Tensor)
        or not examples[0].is_floating_point()
    ):
        return skip("requires a floating-point input signature")
    if any(
        getattr(nn.modules.module, "_global_" + name + "_hooks", None)
        for name in ("forward", "forward_pre", "backward", "backward_pre")
    ):
        return skip("global module hooks require ordinary execution")
    if any(not _replayable(block) for block in chain.modules):
        return skip(
            "block replay requires pure, hook-free modules with no mutable buffers"
        )
    try:
        facts, blocks, shared = _measure(chain, examples[0], dtype, target)
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        return skip(f"Unavailable block accounting: {exc}")
    limit: int | None = (
        None if memory_budget_mb is None else int(memory_budget_mb * 1_000_000)
    )
    selected: checkpoints.Plan = checkpoints.plan(
        facts, limit, objective == "memory", shared
    )
    sites: list[int] = selected.indices
    row.update(
        {
            "reason": selected.reason,
            "line": chain.calls[0].lineno,
            "feasible": selected.feasible,
            "block_indices": sites if selected.feasible else [],
            "saved_bytes_before": selected.baseline_bytes,
            "saved_bytes_after": selected.selected_bytes
            if selected.feasible
            else selected.baseline_bytes,
            "minimum_candidate_bytes": selected.selected_bytes
            if not selected.feasible
            else None,
            "blocks": [
                {
                    "index": i,
                    "shape": list(block.shape),
                    "saved_bytes": fact.saved_bytes,
                    "checkpoint_bytes": fact.checkpoint_bytes,
                    "recompute_seconds": fact.recompute_seconds,
                }
                for i, (block, fact) in enumerate(zip(blocks, facts, strict=True))
            ],
            "fixed_bytes": shared,
            "extra_forward_seconds": selected.recompute_seconds
            if selected.feasible
            else 0.0,
            "scope_detail": "saved activation storage; excludes weights, optimizer state and workspace",
        }
    )
    if not sites or not selected.feasible:
        return skip(selected.reason)
    contracts: dict[int, tuple[tuple[int, ...], str, tuple[str, ...]]] = {
        i: (
            blocks[i].shape,
            str(parse_dtype(dtype)),
            tuple(type(m).__qualname__ for m in chain.modules[i].modules()),
        )
        for i in sites
    }
    prefix: str = "_pl_"
    while prefix in source:
        prefix += "_"
    replacements: list[tuple[int, int, str]] = []
    offsets: list[int] = [0]
    code: bytes = source.encode("utf-8")
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    def change(node: ast.expr, text: str) -> None:
        first: int = offsets[node.lineno - 1] + node.col_offset
        assert node.end_lineno is not None and node.end_col_offset is not None
        last: int = offsets[node.end_lineno - 1] + node.end_col_offset
        replacements.append((first, last, text))

    if chain.loop is not None:
        loop: ast.For = chain.loop
        change(loop.target, f"{prefix}index, {ast.unparse(loop.target)}")
        change(loop.iter, f"{prefix}enumerate({ast.unparse(loop.iter)})")
    for i, call in enumerate(chain.calls):
        if chain.loop is None and i not in sites:
            continue
        position: str = prefix + "index" if chain.loop else str(i)
        change(
            call,
            f"{prefix}checkpoint({ast.unparse(call.func)}, {ast.unparse(call.args[0])}, {position})",
        )
    for start, end, text in sorted(replacements, reverse=True):
        code = code[:start] + text.encode() + code[end:]
    outer: ast.stmt = next(item for item in tree.body if entries[0] in ast.walk(item))
    insert_at: int = offsets[
        min([outer.lineno, *(d.lineno for d in getattr(outer, "decorator_list", []))])
        - 1
    ]
    helper: str = (
        ("from builtins import enumerate as _pl_enumerate\n" if chain.loop else "")
        + _helpers(_HELPER, "_pl_")
        + _HELPER
    )
    signatures: str = "\n".join(
        f"        {contracts.get(i)!r}," for i in range(len(blocks))
    )
    helper = helper.replace("_CONTRACTS_", signatures)
    if "\r\n" in source:
        helper = helper.replace("\n", "\r\n")
    row["status"] = "applied"
    emitted: bytes = (
        code[:insert_at] + helper.replace("_pl_", prefix).encode() + code[insert_at:]
    )
    return RewriteResult(emitted.decode(), {}, [row])
