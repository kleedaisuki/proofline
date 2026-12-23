"""A reused forward has one installed cut and one private tape per visit."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_UNIT: str = """import torch
from torch import nn

class Unit(nn.Module):
    def __init__(self):
        super().__init__()
        self.ops = nn.Sequential(
            nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(),
            nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 8),
        )

    def forward(self, x):
        return self.ops(x)
"""

_STACK: str = """from torch import nn

class Unit(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 8))
            for _ in range(4)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
"""

_EXPLICIT: str = """from torch import nn

class Unit(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 32)
        self.down = nn.Linear(32, 8)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.up(x)
        x = self.act(x)
        x = self.down(x)
        x = self.act(x)
        x = self.up(x)
        x = self.act(x)
        return self.down(x)
"""

_CALLS: str = """
class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.unit = Unit()

    def forward(self, x):
        return self.unit(x)

class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.unit = Unit()

    def forward(self, a, b):
        return self.unit(a), self.unit(b)

class Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = Wrapper()

    def forward(self, a, b):
        return self.path(a), self.path(b)

class Slots(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Unit() for _ in range(3))

    def forward(self, x):
        out = []
        for layer in self.layers:
            out.append(layer(x))
        return tuple(out)
"""


def _decision(report: dict[str, Any]) -> dict[str, Any]:
    (site,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    assert site["symbol"] == "model.Unit.forward"
    return site


def _train(
    torch: Any, model: Any, args: tuple[Any, ...]
) -> tuple[int, tuple[Any, ...]]:
    leaves: tuple[Any, ...] = (*args, *model.parameters())
    resident: set[int] = {x.untyped_storage().data_ptr() for x in leaves}
    live: dict[int, int] = {}

    def pack(x: Any) -> Any:
        storage: Any = x.untyped_storage()
        if storage.data_ptr() not in resident:
            live[storage.data_ptr()] = storage.nbytes()
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        outputs: tuple[Any, ...] = model(*args)
    loss: Any = sum(y.square().mean() for y in outputs)
    grads: tuple[Any, ...] = torch.autograd.grad(loss, leaves)
    return sum(live.values()), (outputs, grads, torch.get_rng_state())


@pytest.mark.parametrize(
    ("body", "entry", "rows", "peak", "tape"),
    [
        (_UNIT, "Pair", (32, 32), 57344, 57344),
        (_UNIT, "Wrapped", (32, 32), 57344, 57344),
        (_UNIT, "Slots", (32,), 86016, 86016),
        # One call's transient ReLU buffers die before the next, but every
        # earlier tape is still live. Reversing the inputs changes peak only.
        (_STACK, "Pair", (32, 32), 43008, 38912),
        (_STACK, "Pair", (32, 8), 25344, 24320),
        (_STACK, "Pair", (8, 32), 28416, 24320),
        (_EXPLICIT, "Pair", (32, 8), 23040, 23040),
    ],
    ids=[
        "shared",
        "wrapper",
        "slots",
        "workspace",
        "large-first",
        "small-first",
        "explicit",
    ],
)
def test_repeated_forward_storage_and_weight_gradients(
    tmp_path: Path,
    body: str,
    entry: str,
    rows: tuple[int, ...],
    peak: int,
    tape: int,
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "source"
    root.mkdir()
    model: Path = root / "model.py"
    model.write_text(body + _CALLS)
    output: Path = tmp_path / "published"
    names: tuple[str, ...] = ("x",) if entry == "Slots" else ("a", "b")
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        entry=entry,
        inputs={name: [n, 8] for name, n in zip(names, rows, strict=True)},
        backend="torch",
        training=True,
        objective="memory",
        emit_source=output,
    )
    site: dict[str, Any] = _decision(report)
    costs: dict[str, Any] = {v["name"]: v["cost"] for v in site["alternatives"]}
    assert costs["original"]["peak_bytes"] == peak
    assert costs["original"]["saved_activation_bytes"] == tape
    # Compute and traffic remain per-call quantities, even for three slots.
    ordinary: list[dict[str, Any]] = [
        _decision(
            compile_files(
                root,
                stage="optimize",
                entry="Unit",
                inputs={"x": [n, 8]},
                backend="torch",
                training=True,
            )
        )["alternatives"][0]["cost"]
        for n in rows
    ]
    for metric in ("work", "bytes", "launches"):
        assert costs["original"][metric] == sum(c[metric] for c in ordinary) / len(rows)
    selected: dict[str, Any] = costs[site["selected"]]
    assert selected["peak_bytes"] < peak
    if body == _UNIT:
        assert site["selected"] == "checkpoint_0_7"
        assert selected["peak_bytes"] == 28672
        assert selected["saved_activation_bytes"] == 0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(38)
        original: Any = runpy.run_path(str(model))[entry]()
        emitted: Any = runpy.run_path(str(output / model.name))[entry]()
        emitted.load_state_dict(original.state_dict())
        args: tuple[Any, ...] = tuple(
            torch.randn(n, 8, requires_grad=True) for n in rows
        )
        before, expected = _train(torch, original, args)
        after, observed = _train(torch, emitted, args)
        assert before == tape
        assert after == selected["saved_activation_bytes"]
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_unequal_visits_can_straddle_an_independent_training_region(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "source"
    root.mkdir()
    model: Path = root / "model.py"
    center: str = _STACK.replace("class Unit", "class Center").replace("32", "64")
    model.write_text(
        _STACK
        + center
        + """
class Interleave(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Unit()
        self.b = Center()

    def forward(self, x, z, y):
        return self.a(x), self.b(z), self.a(y)
"""
    )
    output: Path = tmp_path / "published"

    def deploy(**options: Any) -> dict[str, Any]:
        return compile_files(
            root,
            stage="optimize",
            entry="Interleave",
            training=True,
            backend="torch",
            inputs={"x": [32, 8], "z": [32, 8], "y": [8, 8]},
            **options,
        )["deployment"]["memory"]

    original: dict[str, Any] = deploy()
    # A visits share a definition, not an execution slot. Grouping A,A,B
    # would move the small input's 4,864-byte tape ahead of B's workspace.
    assert original["priced_regions"] == 2
    assert original["checkpoint_peak_bytes"] == max(
        23552, 19456 + 44032, 19456 + 35840 + 5888
    )
    optimized: dict[str, Any] = deploy(objective="memory", emit_source=output)
    assert optimized["checkpoint_peak_bytes"] < original["checkpoint_peak_bytes"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(65)
        reference: Any = runpy.run_path(str(model))["Interleave"]()
        compiled: Any = runpy.run_path(str(output / model.name))["Interleave"]()
        compiled.load_state_dict(reference.state_dict())
        args: tuple[Any, ...] = tuple(
            torch.randn(n, 8, requires_grad=True) for n in (32, 32, 8)
        )
        before, expected = _train(torch, reference, args)
        after, observed = _train(torch, compiled, args)
        assert before == original["checkpoint_saved_bytes"] == 60160
        assert after == optimized["checkpoint_saved_bytes"] < before
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_independent_roots_keep_the_single_visit_frontier(tmp_path: Path) -> None:
    source: str = _UNIT
    for name in ("Prediction", "Reconstruction"):
        source += f"""
class {name}(nn.Module):
    def __init__(self):
        super().__init__()
        self.unit = Unit()
        self.state = nn.Parameter(torch.randn(32, 8))

    def forward(self):
        return self.unit(self.state)
"""
    model: Path = tmp_path / "model.py"
    model.write_text(source)
    for entry in ("Prediction", ""):
        site: dict[str, Any] = _decision(
            compile_files(
                model, stage="optimize", entry=entry, training=True, objective="memory"
            )
        )
        assert site["alternatives"][0]["cost"]["saved_activation_bytes"] == 28672
        assert all(v["name"] != "checkpoint_0_7" for v in site["alternatives"])
