"""Blind indexed reductions, falsification witnesses and public entry points."""
import ast
import json
import math
from pathlib import Path
import subprocess
import sys

try:
    from jsonschema import Draft7Validator
except ImportError:
    Draft7Validator = None
import pytest

import proofline as pl
from proofline.mcp_server import handle_mcp_message


ROOT = Path(__file__).resolve().parents[1]
MODULES = ("loop_ir", "monoid_synth", "monoid_triton_emit")
DIMS = dict(i=256, j=8192, k=16, d=32)
DIMS_TEXT = ",".join(f"{k}={v}" for k, v in DIMS.items())
DOT = "sum_k(A[i,k]*B[j,k])"
RATIO = "sum_j(exp(x)*C[j,d])/sum_j(exp(x))"
EXPR = f"x={DOT}; {RATIO}"
ARGS = dict(action="monoid", expression=EXPR, dim_sizes=DIMS)


def run_python(*args):
    return subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", *args],
        cwd=ROOT, capture_output=True, encoding="utf-8",
    )


@pytest.mark.parametrize("module", MODULES)
def test_anonymous_source(module):
    source = (ROOT / "proofline" / "discovery" / f"{module}.py").read_text(encoding="utf-8").casefold()
    for word in ("attention", "softmax", "flash", "layernorm", "rmsnorm", "welford",
                 "crossentropy", "cross_entropy", "sink", "diff_attn"):
        assert word not in source


def test_lazy_exports():
    proc = run_python("-c", """
import importlib, sys, time
heavy = {"torch", "numpy", "sympy", "z3"}
start = time.perf_counter()
import proofline as p
elapsed = time.perf_counter() - start
assert elapsed < 0.050, elapsed
assert not heavy.intersection(sys.modules)
for name in ("loop_ir", "monoid_synth", "monoid_triton_emit"):
    assert "proofline." + name not in sys.modules
    mod = importlib.import_module("proofline." + name)
    for symbol in p._EXPORTS_BY_MOD[name]:
        assert getattr(p, symbol) is getattr(mod, symbol)
    assert not heavy.intersection(sys.modules)
""")
    assert proc.returncode == 0, proc.stderr


def test_core_without_numpy():
    proc = run_python("-c", f"""
import sys, ast, json
sys.modules['numpy'] = None
import proofline as p
dims = {DIMS!r}
ir = p.parse_index_expr({EXPR!r})
hbm = p.find_hbm_bottleneck_tensors(ir, dims)
assert hbm['naive_hbm_bytes'] > hbm['ideal_streamed_hbm_bytes']
rep = p.discover_online_algorithm(ir, dims, verify_cpu=False)
spec = rep['monoid_spec']
assert p.verify_monoid_z3(spec)['associativity_proved']
assert p.solve_remat_min_cut(spec, hbm, dims)['recommended_save_set'] == 'summary_and_output'
emit = p.emit_monoid_triton_kernel(rep, verify_cpu=False)
ast.parse(emit['code'])
json.dumps([rep, emit], allow_nan=False)
assert sys.modules['numpy'] is None and 'torch' not in sys.modules
""")
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("expr,dims,feature", [
    (EXPR, DIMS, "ratio"),
    (f"x=where(j<=i,{DOT},-inf); {RATIO}", DIMS, "mask_ir"),
    ("log(sum_j(exp(X[i,j])))-X[i,Y[i]]", dict(i=256, j=8192), "epilogue_extra"),
    (f"x={DOT}+U[i,j]; m=max(max_j(x),0.375); "
     "sum_j(exp(x-m)*C[j,d])/(sum_j(exp(x-m))+exp(0.375-m))", DIMS, "offset_ir"),
    ("u=sum_j(X[i,j])/sum_j(1); sum_j(square(X[i,j]-u))/sum_j(1)",
     dict(i=256, j=8192), "center"),
    (f"x={DOT}; y=sum_k(P[i,k]*Q[j,k]); {RATIO}-0.3*({RATIO.replace('x)', 'y)')})",
     DIMS, "product"),
], ids=["ratio", "causal", "gather", "offset", "variance", "product"])
def test_blind_discovery(expr, dims, feature):
    rep = pl.discover_online_algorithm(expr, dims)
    assert rep["exact_monoid_found"] is True
    assert rep["reduction_axis"] == "j"
    branches = rep["monoid_spec"]["branches"]
    assert len(branches) == (2 if feature == "product" else 1)
    if feature.endswith("_ir") or feature == "epilogue_extra":
        assert branches[0][feature]
    if feature == "center":
        assert rep["monoid_family"] == "polynomial_centering_shift"
    assert rep["z3_proof"]["associativity_proved"] is True
    cut = rep["remat_min_cut"]
    assert cut["recommended_save_set"] == "summary_and_output", cut
    assert cut["hbm_saved_vs_full_x"] > 1
    assert rep["cpu_parity"]["verified"] is True, rep["cpu_parity"]
    emit = pl.emit_monoid_triton_kernel(rep)
    assert emit["ast_valid"] and emit["split_axis_enabled"]
    ast.parse(emit["code"])
    parity = emit["cpu_tiled_parity"]
    assert parity["verified"] is True and parity["split_verified"] is True, parity
    json.dumps([rep, emit], allow_nan=False)


@pytest.mark.parametrize("op", ["sin", "relu"])
def test_falsification(op):
    rep = pl.discover_online_algorithm(f"sum_j({op}({DOT})*C[j,d])", DIMS)
    assert rep["exact_monoid_found"] is False
    assert "NON_HOMOMORPHIC" in rep["falsification_reason"]
    w = rep["falsification_witness"]
    fn = math.sin if op == "sin" else lambda x: max(x, 0)
    x, y, c = w["x1"], w["x2"], w["c"]
    residual = abs(fn(x+c)*fn(y) - fn(y+c)*fn(x))
    assert residual > 0 and w["residual"] == pytest.approx(residual)
    with pytest.raises(ValueError):
        pl.emit_monoid_triton_kernel(rep)


@pytest.mark.parametrize("budget", [5e-2, 1e-9])
def test_approximation_gate(budget):
    rep = pl.discover_online_algorithm(f"sum_j(sin({DOT})*C[j,d])", DIMS, max_rel_error=budget)
    approx = rep["approximate_discovery"]
    candidates = approx["candidates"]
    assert any(c["measured_rms_rel_err"] > budget for c in candidates)
    valid = [c for c in candidates if c["measured_rms_rel_err"] <= budget]
    assert approx["feasible"] == valid
    if budget == 1e-9:
        assert not valid and approx["recommended"] is None
    else:
        assert approx["recommended"] in valid
        assert approx["recommended"]["measured_rms_rel_err"] <= budget


def rpc(method, **params):
    return handle_mcp_message(dict(jsonrpc="2.0", id=1, method=method, params=params))["result"]


def call(args):
    return rpc("tools/call", name="proofline_discover", arguments=args)


@pytest.mark.parametrize("invalid", [
    {"dim_sizes": dict(DIMS, j=True)}, {"dim_sizes": []}, {"gpu": "2xh100"},
    {"block_r": True}, {"block_out": 0}, {"verify_cpu": 1}, {"emit_triton": "false"},
    {"input_scale": True}, {"input_scale": float("nan")}, {"input_scale": -1},
    {"max_rel_error": float("inf")}, {"max_rel_error": 0}, {"max_rel_error": False},
    {"verify_z3": None}, {"out_path": ""}, {"emit_code": True},
])
def test_mcp_rejects_invalid(invalid):
    assert call(ARGS | invalid)["isError"] is True


def test_schema_and_mcp(tmp_path):
    tools = rpc("tools/list")["tools"]
    assert "proofline_solve" in {tool["name"] for tool in tools}
    schema = next(t["inputSchema"] for t in tools if t["name"] == "proofline_discover")
    args = dict(ARGS, out_path=str(tmp_path / "generated.py"), block_r=32, block_out=16, split_axis=False,
                emit_backward_remat=False, verify_cpu=False, verify_z3=False)
    if Draft7Validator is not None:
        Draft7Validator.check_schema(schema)
        validator = Draft7Validator(schema)
        validator.validate(args)
        for key in ("expression", "dim_sizes"):
            assert not validator.is_valid({k: v for k, v in args.items() if k != key})
        assert not validator.is_valid(dict(args, emit_code=True))
    path = tmp_path / "generated.py"
    result = call(args)
    assert not result["isError"], result
    rep = json.loads(result["content"][0]["text"])
    assert rep["cpu_parity"] is rep["z3_proof"] is None
    emit = rep["triton_emit"]
    assert emit["cpu_tiled_parity"] is None
    assert not emit["split_axis_enabled"] and not emit["backward_remat_emitted"]
    assert emit["tile_config"]["block_r"] == 32 and emit["tile_config"]["block_out"] == 16
    assert path.read_text(encoding="utf-8") == emit["code"]


def test_cli(tmp_path):
    path = tmp_path / "kernel.py"
    proc = run_python("-m", "proofline.cli", "discover", "monoid", EXPR, "--dims", DIMS_TEXT,
                      "--emit-triton", "--out", str(path), "--json")
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(proc.stdout)
    assert rep["z3_proof"]["associativity_proved"] and rep["cpu_parity"]["verified"]
    assert path.read_text(encoding="utf-8") == rep["triton_emit"]["code"]
    ast.parse(rep["triton_emit"]["code"])


def test_cli_text_and_negative_output(tmp_path, capsys):
    from proofline.subcommands import _cmd_discover

    path = tmp_path / "result.py"
    opts = ["--dims", DIMS_TEXT, "--out", str(path), "--no-z3", "--no-verify-cpu",
            "--no-split-axis", "--no-backward-remat"]
    _cmd_discover(["monoid", EXPR, *opts])
    text = capsys.readouterr().out
    assert "Monoid discovery" in text and "Monoid Triton emit" in text
    original = path.read_bytes()
    _cmd_discover(["monoid", f"sum_j(relu({DOT})*C[j,d])", *opts, "--json"])
    assert "triton_emit" not in json.loads(capsys.readouterr().out)
    assert path.read_bytes() == original
