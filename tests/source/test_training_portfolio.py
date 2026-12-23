"""Two independent outputs keep both training tapes live in one forward."""

from __future__ import annotations

import runpy
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

torch: Any = pytest.importorskip("torch")

_KIB: int = 1024
_SOURCE: str = """from torch import nn

class Twins(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Sequential(
            nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8), nn.GELU(),
            nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8),
        )
        self.right = nn.Sequential(
            nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 8), nn.GELU(),
            nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 8),
        )

    def forward(self, x, y):
        a = self.left(x)
        b = self.right(y)
        return a, b
"""


def _train(model: Any, x: Any, y: Any) -> tuple[int, tuple[Any, ...]]:
    # Inputs and weights are already resident. Count each allocation only once,
    # including when autograd packs multiple views of the same storage.
    resident: set[int] = {
        t.untyped_storage().data_ptr()
        for t in (x, y, *model.parameters(), *model.buffers())
    }
    tape: dict[int, int] = {}

    def pack(t: Any) -> Any:
        storage: Any = t.untyped_storage()
        if storage.data_ptr() not in resident:
            tape[storage.data_ptr()] = storage.nbytes()
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        a, b = model.train()(x, y)
    for output in (a, b):
        tape.pop(output.untyped_storage().data_ptr(), None)
    grads: tuple[Any, ...] = torch.autograd.grad(
        a.square().sum() + b.square().sum(), (x, y, *model.parameters())
    )
    return sum(tape.values()), (a, b, *grads)


def _saved(choice: dict[str, Any]) -> int:
    return int(choice["cost"]["saved_activation_bytes"])


def _peak(left: dict[str, Any], right: dict[str, Any]) -> int:
    # When right runs, left's transient memory is free but its tape survives.
    return max(int(left["peak_bytes"]), _saved(left) + int(right["peak_bytes"]))


@pytest.mark.parametrize("case", ["ordinary", "shared_budget", "memory", "infeasible"])
def test_independent_training_tapes_share_one_peak(tmp_path: Path, case: str) -> None:
    source: Path = tmp_path / "source"
    source.mkdir()
    path: Path = source / "net.py"
    path.write_text(_SOURCE, encoding="utf-8")
    target: Path = tmp_path / "deployed"

    def deploy(**options: Any) -> dict[str, Any]:
        return compile_files(
            path,
            stage="optimize",
            training=True,
            backend="torch",
            entry="Twins",
            inputs={"x": [32, 8], "y": [32, 8]},
            **options,
        )["deployment"]

    def sites(deployment: dict[str, Any]) -> list[dict[str, Any]]:
        # The narrower branch runs first regardless of report order.
        return sorted(
            (
                s
                for s in deployment["decisions"]
                if s["rule"] == "activation_checkpoint"
            ),
            key=lambda s: _saved(s["alternatives"][0]),
        )

    options: dict[str, Any] = {}
    if case == "shared_budget":
        # Make replaying the right branch expensive. Its original fits exactly
        # when the first branch sheds its entire tape, even at unchanged local peak.
        timings: dict[str, dict[str, int]] = {
            s["site"]: {
                v["name"]: 10 if v["name"] == "original" else replay
                for v in s["alternatives"]
            }
            for s, replay in zip(sites(deploy()), (11, 100), strict=True)
        }
        options.update(memory_budget=34 * _KIB, profile={"measurements": timings})
    elif case == "memory":
        options.update(objective="memory")
    elif case == "infeasible":
        options.update(memory_budget=17 * _KIB)

    deployment: dict[str, Any] = deploy(emit_source=target, **options)
    memory: dict[str, Any] = deployment["memory"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(319)
        reference: Any = runpy.run_path(str(path))["Twins"]()
        deployed: Any = runpy.run_path(str(target / path.name))["Twins"]()
        deployed.load_state_dict(reference.state_dict(), strict=True)
        x, y = (torch.randn(32, 8, requires_grad=True) for _ in range(2))
        before, expected = _train(reference, x, y)
        after, actual = _train(deployed, x, y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Each branch saves four wide tensors and two 32x8 tensors in float32.
    assert before == (18 + 34) * _KIB
    left, right = sites(deployment)
    selected: list[dict[str, Any]] = [
        v
        for s in (left, right)
        for v in s["alternatives"]
        if v["name"] == s["selected"]
    ]
    assert memory["priced_regions"] == 2
    assert memory["peak_bytes"] == _peak(*selected)
    assert memory["checkpoint_saved_bytes"] == after == sum(map(_saved, selected))
    if case == "ordinary":
        assert after == before == memory["peak_bytes"]
    elif case == "shared_budget":
        assert memory["feasible"] is True
        assert _saved(selected[0]) == 0
        assert right["selected"] == "original"
        assert after == memory["peak_bytes"] == 34 * _KIB
    else:
        minimum: int = min(
            _peak(a, b)
            for a, b in product(left["alternatives"], right["alternatives"])
            if a["legal"] and b["legal"]
        )
        assert memory["peak_bytes"] == minimum == 18 * _KIB
        if case == "infeasible":
            assert memory["feasible"] is False
