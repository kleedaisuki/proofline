"""Static lowering through the public AST adapter, without model execution."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files


def _functions(root: Path, **sources: str) -> dict[str, dict[str, Any]]:
    for name, source in sources.items():
        (root / f"{name}.py").write_text(source, encoding="utf-8")
    program: dict[str, Any] = compile_files([root], stage="compile")["program"]
    return {f["symbol"]: f for f in program["functions"]}


def test_cross_file_helper_closure_and_path_guards(tmp_path: Path) -> None:
    helpers: str = """import torch as t
def select(x, b):
    return t.mm(mat2=b, input=x)
def unrelated():
    raise RuntimeError
"""
    source: str = """from torch.nn import Module
from helpers import select as project
class Layer(Module):
    def forward(self, 输入, b):
        if 输入.sum().item() > 0:
            return project(输入, b)
        return 输入 @ b
"""
    functions: dict[str, dict[str, Any]] = _functions(
        tmp_path, model=source, helpers=helpers
    )
    assert set(functions) == {"model.Layer.forward", "helpers.select"}
    fn: dict[str, Any] = functions["model.Layer.forward"]
    scopes: dict[int, str] = {b["id"]: b["kind"] for b in fn["blocks"]}
    terms: dict[int, dict[str, Any]] = {t["id"]: t for t in fn["terms"]}
    yes, no = (terms[i] for i in fn["outputs"])
    assert scopes[yes["block"]] == "then" and scopes[no["block"]] == "else"
    assert yes["target"] == "helpers.select"
    assert no["op"] == "matmul"
    assert yes["inputs"] == no["inputs"]
    loc: dict[str, int] = yes["location"]
    assert source.encode()[loc["begin"] : loc["end"]].decode() == "project(输入, b)"
    fn = functions["helpers.select"]
    product: dict[str, Any] = next(t for t in fn["terms"] if t["op"] == "matmul")
    assert product["inputs"] == [t["id"] for t in fn["terms"] if t["op"] == "argument"]


def test_bindings_writes_dropout_and_escaped_alias(tmp_path: Path) -> None:
    source: str = """import torch
from torch.nn import Module, functional as F
class Layer(Module):
    def forward(self, x, p, mask):
        v = x.view(-1)
        v.add_(1)
        r = F.scaled_dot_product_attention(x, x, x, dropout_p=p)
        torch.add(x, r, out=x)
        if mask is not None:
            v = v * mask
        return v
"""
    fn: dict[str, Any] = _functions(tmp_path, ex=source)["ex.Layer.forward"]
    terms: dict[str, dict[str, Any]] = {t["op"]: t for t in fn["terms"]}
    view: dict[str, Any] = terms["view"]
    assert view["alias"] == view["inputs"][0]
    assert terms["add_"]["effect"] == terms["add"]["effect"] == "write"
    assert terms["add_"]["alias"] == view["id"]
    assert terms["add"]["alias"] == view["alias"]
    assert terms["scaled_dot_product_attention"]["effect"] == "random"
    assert terms["phi"]["inputs"] == [
        terms["is_not"]["id"],
        terms["mul"]["id"],
        view["id"],
    ]


def test_explicit_grid_is_distinct_from_indexed_python_callable(tmp_path: Path) -> None:
    kernel: str = """import triton as tr
import triton.language as tl
@tr.jit
def kernel(x, y, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, tl.load(x + i))
"""
    source: str = """from torch import nn
from ops import kernel
class Model(nn.Module):
    def forward(self, x, y, funcs):
        kernel[(4,)](x, y, BLOCK=32)
        return funcs[0](y)
"""
    functions: dict[str, dict[str, Any]] = _functions(
        tmp_path, ops=kernel, model=source
    )
    fn: dict[str, Any] = functions["model.Model.forward"]
    (launch,) = (t for t in fn["terms"] if t["op"] == "gpu.launch")
    assert launch["target"] == "ops.kernel"
    assert launch["effect"] == "opaque"
    assert fn["terms"][launch["inputs"][0]]["op"] == "tuple"
    assert fn["terms"][fn["outputs"][0]]["attributes"]["indirect"] == "true"
    terms: dict[str, dict[str, Any]] = {
        t["op"]: t for t in functions["ops.kernel"]["terms"]
    }
    assert terms["gpu.load"]["effect"] == "state"
    assert terms["gpu.store"]["effect"] == "write"
    assert terms["gpu.store"]["writes"] == terms["gpu.store"]["inputs"][:1]


def test_dynamic_projection_uses_default_dimensions_and_keeps_host_predicate() -> None:
    example: Path = Path(__file__).parents[2] / "examples" / "source_export.py"
    study: dict[str, Any] = compile_files(
        [example],
        stage="optimize",
        entry="DynamicProjection",
        inputs={"x": [256, 16]},
        semantics="algebraic",
    )
    model: dict[str, Any] = next(
        m
        for m in study["program"]["models"]
        if m["symbol"].endswith(".DynamicProjection")
    )
    assert model["members"][0]["type"]["shape"] == ["width", "expansion"]
    function: dict[str, Any]
    (function,) = study["optimization"]["functions"]
    edit: dict[str, Any]
    (edit,) = (e for e in function["edits"] if e["action"] == "reassociate")
    assert edit["original_work"] == 16 * edit["replacement_work"] == 4_194_304
    launches: list[list[str]] = []
    for block in function["blocks"]:
        operators: dict[int, str] = {i["id"]: i["op"] for i in block["instructions"]}
        launches.extend(
            [operators[i] for i in launch["members"]] for launch in block["launches"]
        )
    assert ["add", "relu", "mul"] in launches
    assert all("gt" not in launch for launch in launches)
