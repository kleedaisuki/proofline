"""Observe activation storage and backward across adjacent source containers."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

torch: Any = pytest.importorskip("torch")

_PAIR: str = """from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 16))
        self.b = nn.Sequential(nn.GELU(), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 8))

    def forward(self, x):
"""

_STACKS: str = """from torch import nn

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
        self.drop = nn.Dropout(.25)

    def forward(self, x, bias, scale):
        return self.drop(self.fc(x)) + bias * scale

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.ModuleList(Block() for _ in range(2))
        self.second = nn.ModuleList(Block() for _ in range(5))

    def forward(self, x, bias):
        for layer in self.first:
            x = layer(x, bias, scale=0.25)
        for layer in self.second:
            x = layer(x, bias=bias, scale=0.75)
        return x
"""


def _publish(
    tmp_path: Path,
    source: str,
    inputs: tuple[Any, ...],
    *,
    early_stop: bool = True,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    root: Path = tmp_path / "source"
    root.mkdir()
    module: Path = root / "network.py"
    module.write_text(source, encoding="utf-8")
    target: Path = tmp_path / "published"
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        backend="torch",
        training=True,
        objective="memory",
        entry="Net",
        profile={"checkpoint_early_stop": early_stop},
        inputs={name: list(x.shape) for name, x in zip(("x", "bias"), inputs)},
        emit_source=target,
    )
    decisions: list[dict[str, Any]] = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    reference: Any = runpy.run_path(str(module))["Net"]()
    compiled: Any = runpy.run_path(str(target / module.name))["Net"]()
    compiled.load_state_dict(reference.state_dict())
    return reference, compiled, decisions


def _train(model: Any, inputs: tuple[Any, ...]) -> tuple[int, tuple[Any, ...]]:
    # Count allocations, not tensor handles: views and shared weights may be
    # visited by hooks repeatedly. Inputs and parameters outlive this region.
    resident: set[int] = {
        x.untyped_storage().data_ptr()
        for x in (*model.parameters(), *model.buffers(), *inputs)
    }
    retained: dict[int, int] = {}

    def pack(tensor: Any) -> Any:
        storage: Any = tensor.untyped_storage()
        if storage.data_ptr() not in resident:
            retained[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result: Any = model(*inputs)
    outputs: tuple[Any, ...] = result if isinstance(result, tuple) else (result,)
    loss: Any = sum(y.square().sum() for y in outputs)
    gradients: tuple[Any, ...] = torch.autograd.grad(
        loss, (*inputs, *model.parameters())
    )
    return sum(retained.values()), (
        outputs,
        gradients,
        model.state_dict(),
        torch.get_rng_state(),
    )


def _compare(reference: Any, compiled: Any, inputs: tuple[Any, ...]) -> tuple[int, int]:
    state: Any = torch.get_rng_state()
    before, expected = _train(reference, inputs)
    torch.set_rng_state(state)
    after, actual = _train(compiled, inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return before, after


def _crosses(name: str, boundary: int) -> bool:
    # Each pair names a half-open checkpoint in the concatenated layer order.
    if name == "original":
        return False
    endpoints: list[int] = [int(n) for n in name.removeprefix("checkpoint_").split("_")]
    return any(
        a < boundary < b for a, b in zip(endpoints[::2], endpoints[1::2], strict=True)
    )


@pytest.mark.parametrize(
    "body",
    [
        """        x = self.a(x)
        x = self.b(x)
        return x
""",
        "        return self.b(self.a(x))\n",
    ],
    ids=["successive-bindings", "nested-expression"],
)
@pytest.mark.parametrize("early_stop", (False, True), ids=["full", "early-stop"])
def test_sequential_containers_share_one_activation_tape(
    tmp_path: Path, body: str, early_stop: bool
) -> None:
    from torch.utils.checkpoint import set_checkpoint_early_stop

    source: str = _PAIR + body
    with torch.random.fork_rng(devices=[]), set_checkpoint_early_stop(early_stop):
        torch.random.default_generator.manual_seed(945)
        inputs: tuple[Any, ...] = (torch.randn(32, 8, requires_grad=True),)
        reference, compiled, (site,) = _publish(
            tmp_path, source, inputs, early_stop=early_stop
        )
        before, after = _compare(reference, compiled, inputs)
        options: dict[str, Any] = {v["name"]: v for v in site["alternatives"]}
        original: dict[str, Any] = options["original"]
        selected: dict[str, Any] = options[site["selected"]]
        # All six internal tensors are retained in the ordinary forward.
        assert before == 32 * 4 * (32 + 32 + 16 + 16 + 64 + 64)
        assert (
            before
            == original["peak_bytes"]
            == original["cost"]["saved_activation_bytes"]
        )
        assert after == selected["cost"]["saved_activation_bytes"] < before
        assert selected["peak_bytes"] < original["peak_bytes"]
        # A single [0,4) crosses Sequential boundaries. Two intervals
        # [0,3) and [3,5) reach the same peak but both can skip a GEMM
        # when autograd stops at the last input save.
        joint: dict[str, Any] = options["checkpoint_0_4"]
        split: dict[str, Any] = options["checkpoint_0_3_3_5"]
        assert joint["peak_bytes"] == split["peak_bytes"] == 18_432
        assert _crosses(site["selected"], 3) is not early_stop
        assert (split["replay"]["work"] < joint["replay"]["work"]) is early_stop

        observed: list[str] = []
        with compiled.b.register_forward_hook(lambda *_: observed.append("b")):
            _compare(reference, compiled, inputs)
        assert observed == ["b"]


def test_replay_across_loops_keeps_each_layers_arguments_and_rng(
    tmp_path: Path,
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(216)
        inputs: tuple[Any, ...] = (
            torch.randn(32, 8, requires_grad=True),
            torch.randn(8, requires_grad=True),
        )
        reference, compiled, (site,) = _publish(tmp_path, _STACKS, inputs)
        # Rebinding the same loop variable is common in encoder/decoder code.
        assert _crosses(site["selected"], 2)
        before, after = _compare(reference, compiled, inputs)
        assert after < before


def test_sequential_slots_in_two_lists_share_the_following_projection_tape(
    tmp_path: Path,
) -> None:
    source: str = """from torch import nn

class Net(nn.Module):
    def __init__(self, width=8, depth=4):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))
        self.b = nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))
        self.c = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))
            for _ in range(depth)
        )
        self.d = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 16), nn.GELU(), nn.Linear(16, width))
            for _ in range(depth)
        )

    def forward(self, x):
        for layer in self.c:
            x = layer(x)
        for layer in self.d:
            x = layer(x)
        x = self.a(x)
        return self.b(x)
"""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(726)
        inputs: tuple[Any, ...] = (torch.randn(256, 8, requires_grad=True),)
        reference, compiled, (site,) = _publish(tmp_path, source, inputs)
        before, after = _compare(reference, compiled, inputs)
        options: dict[str, Any] = {v["name"]: v for v in site["alternatives"]}
        # Ten MLPs each hold two width-16 tensors and share nine width-8 edges.
        assert before == 256 * 4 * (10 * 32 + 9 * 8)
        assert before == options["original"]["cost"]["saved_activation_bytes"]
        assert (
            after
            == options[site["selected"]]["cost"]["saved_activation_bytes"]
            < before
        )


@pytest.mark.parametrize(
    "body",
    [
        """        skip = self.a(x)
        y = self.b(skip)
        return y, skip
""",
        """        x = self.a(x)
        skip = x
        x = self.b(x)
        return x, skip
""",
    ],
    ids=["live-intermediate", "local-alias"],
)
def test_container_boundary_output_can_escape_to_the_loss(
    tmp_path: Path, body: str
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(413)
        inputs: tuple[Any, ...] = (torch.randn(32, 8, requires_grad=True),)
        reference, compiled, _ = _publish(tmp_path, _PAIR + body, inputs)
        _compare(reference, compiled, inputs)
