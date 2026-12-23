"""Exercise emitted row panels and the eager paths that share their parameters."""

from __future__ import annotations

import runpy
import weakref
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

pytest.importorskip("torch")
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

Record = dict[str, Any]
Storage = weakref.ReferenceType[torch.UntypedStorage]
_EXAMPLE: Path = Path(__file__).parents[2] / "examples" / "source_export.py"
_RETURN: str = "return self.down(torch.relu(self.up(x)))"
_LOCALS: str = """z = self.up(x)
        activated = torch.relu(z)
        return self.down(activated)"""


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_panels() -> Iterator[None]:
    threads: int = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(319)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


class _Workspace(TorchDispatchMode):
    """Track unique live CPU storage without retaining tensors or adding hooks."""

    def __init__(self, x: Tensor, model: nn.Module) -> None:
        super().__init__()
        self.resident: set[Storage] = {
            weakref.ref(t.untyped_storage())
            for t in (x, *model.parameters(), *model.buffers())
        }
        self.history: list[dict[Storage, int]] = [{}]
        self.rows: list[int] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: Record | None = None,
    ) -> Any:
        out: Any = func(*args, **(kwargs or {}))
        if isinstance(out, Tensor):
            if func._schema.name in {"aten::relu", "aten::gelu"}:
                self.rows.append(out.size(-2))
            live: dict[Storage, int] = {
                ref: size for ref, size in self.history[-1].items() if ref() is not None
            }
            storage: torch.UntypedStorage = out.untyped_storage()
            key: Storage = weakref.ref(storage)
            if key not in self.resident:
                live[key] = storage.nbytes()
            self.history.append(live)
        return out

    def peak(self, result: Tensor) -> int:
        # Both plans own one caller-visible output. Remove that same allocation
        # from every snapshot, including writes through narrow views.
        output: Storage = weakref.ref(result.untyped_storage())
        return max(
            sum(size for ref, size in live.items() if ref != output)
            for live in self.history
        )


def _publish(
    tmp_path: Path, body: str, *, batched: bool = False, interior: bool = False
) -> tuple[nn.Module, nn.Module, list[Record]]:
    source: Path = tmp_path / "source"
    source.mkdir()
    path: Path = source / "model.py"
    target: Path = tmp_path / "published"
    entry: str = "TrainingStack" if body == "stack" else "Feed"
    bindings: dict[str, int] = {"depth": 3, "width": 8} if body == "stack" else {}
    if body == "stack":
        path.write_bytes(_EXAMPLE.read_bytes())
    else:
        path.write_text(
            f"""import torch
from torch import nn

class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 64)
        self.down = nn.Linear(64, 5)

    def forward(self, x):
        {body}
""",
            encoding="utf-8",
        )

    def streams(**options: Any) -> list[Record]:
        report: Record = compile_files(
            path,
            stage="optimize",
            backend="torch",
            inference=True,
            semantics="algebraic",
            entry=entry,
            bindings=bindings,
            inputs={"x": [2, 67, 8] if batched else [67, 8]},
            **options,
        )
        return [
            d for d in report["deployment"]["decisions"] if d["rule"] == "row_stream"
        ]

    if interior:
        # Price an intermediate panel as fastest. A prime row count guarantees
        # a partial last panel for every width strictly between 1 and 67.
        (site,) = streams()
        choices: list[Record] = sorted(
            site["alternatives"], key=lambda item: item["peak_bytes"]
        )
        assert len(choices) >= 3
        best: Record = choices[len(choices) // 2]
        times: dict[str, int] = {
            item["name"]: 1 if item is best else 10 for item in choices
        }
        decisions: list[Record] = streams(
            emit_source=target, profile={"measurements": {site["site"]: times}}
        )
    else:
        decisions = streams(emit_source=target, objective="memory")
    reference: nn.Module = runpy.run_path(str(path))[entry](**bindings).eval()
    deployed: nn.Module = runpy.run_path(str(target / path.name))[entry](
        **bindings
    ).eval()
    deployed.load_state_dict(reference.state_dict(), strict=True)
    return reference, deployed, decisions


@pytest.mark.parametrize(
    "body", [_RETURN, _LOCALS, "stack"], ids=["return", "locals", "loop"]
)
def test_streamed_private_workspace_matches_live_tensor_storage(
    tmp_path: Path, body: str
) -> None:
    reference, deployed, (site,) = _publish(tmp_path, body)
    x: Tensor = torch.randn(67, 8)
    with torch.no_grad(), _Workspace(x, reference) as before:
        expected: Tensor = reference(x)
    with torch.no_grad(), _Workspace(x, deployed) as after:
        actual: Tensor = deployed(x)
    torch.testing.assert_close(actual, expected)
    assert max(after.rows) < 67
    assert sum(after.rows) == sum(before.rows)
    choices: dict[str, Record] = {v["name"]: v for v in site["alternatives"]}
    assert after.peak(actual) < before.peak(expected)
    assert before.peak(expected) == choices["original"]["peak_bytes"]
    assert after.peak(actual) == choices[site["selected"]]["peak_bytes"]


def test_strided_batched_tail_reload_and_observable_layer_call(tmp_path: Path) -> None:
    reference, deployed, _ = _publish(tmp_path, _LOCALS, batched=True, interior=True)
    x: Tensor = torch.randn(2, 134, 8)[:, ::2]
    with torch.inference_mode():
        with _Workspace(x, deployed) as panels:
            actual: Tensor = deployed(x)
        torch.testing.assert_close(actual, reference(x))
        assert sum(panels.rows) == 67
        assert panels.rows[-1] < panels.rows[0]
        reference.up.bias.add_(1)
        deployed.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(deployed(x), reference(x))
        observed: list[int] = []

        def watch(_: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            observed.append(inputs[0].size(-2))

        with deployed.up.register_forward_pre_hook(watch):
            torch.testing.assert_close(deployed(x), reference(x))
        assert observed == [67]


def test_streamed_stack_can_resume_training_with_dropout(tmp_path: Path) -> None:
    reference, deployed, (site,) = _publish(tmp_path, "stack")
    assert site["selected"] != "original"
    x: Tensor = torch.randn(67, 8, requires_grad=True)

    def step(model: nn.Module) -> tuple[Tensor, ...]:
        torch.random.default_generator.manual_seed(153)
        y: Tensor = model(x)
        return y, *torch.autograd.grad(y.square().sum(), (x, *model.parameters()))

    # Saliency gradients in eval mode and dropout in training mode each
    # require the original whole-tensor call independently.
    torch.testing.assert_close(
        step(deployed.eval()), step(reference.eval()), rtol=0, atol=0
    )
    torch.testing.assert_close(
        step(deployed.train()), step(reference.train()), rtol=0, atol=0
    )
    with torch.no_grad(), _Workspace(x, deployed) as train:
        deployed(x)
    assert train.rows == [67, 67, 67]


@pytest.mark.parametrize("axis", [-2, 2])
def test_softmax_over_rows_remains_a_single_reduction(
    tmp_path: Path, axis: int
) -> None:
    body: str = f"return self.down(torch.softmax(self.up(x), dim={axis}))"
    reference, deployed, sites = _publish(tmp_path, body, batched=True)
    if axis == -2:
        assert not sites
    # Axis 2 is a feature axis in the sample, but becomes the row axis when
    # the caller supplies an extra leading dimension.
    with torch.no_grad():
        for shape in ((2, 67, 8), (1, 2, 67, 8)):
            x: Tensor = torch.randn(*shape)
            torch.testing.assert_close(deployed(x), reference(x))
