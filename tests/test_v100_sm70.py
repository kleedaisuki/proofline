"""CPU-only regression coverage for Volta, mixed KV and stack estimates."""
import json
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

import proofline as pl
from proofline import advisor, cli, mcp_server, ptx_verify, subcommands
from proofline.arch_specs import ArchCapability, compute_sm_occupancy, get_arch_capability
from proofline.autodiff_bounds import dag_from_op
from proofline.devices import GPU_PRESETS as GPUS
from proofline.distributed import INTERCONNECT_PRESETS, infer_interconnect
from proofline.fusion_blueprint import _max_warps_per_sm
from proofline.llm_moe import LLMQuantSpec, analyze_llm_generation, load_hf_config
from proofline.meter import analyze
from proofline.microarch import _effective_tc_dtype, evaluate_microarch_dag
from proofline.ptx_perf import _resolve_device_for_arch


@pytest.mark.parametrize("name,gb,fabric,rate", [
    ("v100", 16, "nvlink2_p2p", 150),
    ("v100_32gb", 32, "nvlink2_p2p", 150),
    ("v100_pcie", 16, "pcie3_p2p", 12.5),
    ("v100_measured", 16, "pcie3_p2p", 10.16),
])
def test_volta_presets(name, gb, fabric, rate):
    gpu = GPUS[name]
    assert gpu.arch == "sm70" and gpu.vram_gb == gb
    assert not (gpu.supports_bf16 or gpu.supports_fp8 or gpu.supports_fp4)
    assert gpu.sfu_flops() == gpu.F_fp32 / 16
    cap = get_arch_capability(gpu)
    assert isinstance(cap, ArchCapability)
    assert cap.max_smem_per_cta_kb == 96.0
    assert cap.max_warps_per_sm == _max_warps_per_sm(gpu) == 64
    assert not cap.has_cp_async and cap.mma_atoms["fp16"][1:] == (8, 8, 4)
    assert compute_sm_occupancy(32, 128, 48 * 1024, gpu)["resident_ctas_per_sm"] == 2
    assert compute_sm_occupancy(32, 128, 96 * 1024 + 1, gpu)["resident_ctas_per_sm"] == 0
    link = infer_interconnect(gpu)
    assert (link.name, link.bw_uni_gbs) == (fabric, rate)
    assert INTERCONNECT_PRESETS[fabric].bw_uni_gbs == (150 if fabric == "nvlink2_p2p" else 12.5)


@pytest.mark.parametrize("name", ["v100", "t4"])
@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp8", "int4", "nvfp4"])
def test_pre_ampere_tensor_cores(name, dtype):
    gpu = GPUS[name]
    assert _effective_tc_dtype(gpu, dtype) == "fp16"
    report = evaluate_microarch_dag(dag_from_op("gemm", gpu, dtype=dtype), gpu)
    assert report["effective_tc_dtype"] == "fp16"
    assert ("lacks native BF16" in " ".join(report["advice"])) == (dtype == "bf16")


def test_advisor_probe(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Tesla V100-SXM2-16GB")
    assert advisor._resolve_gpu_arg("auto") is GPUS["v100"]


@pytest.mark.parametrize("arch,key", [("sm_70", "v100"), ("sm70", "v100"), ("sm_75", "t4"), ("sm75", "t4")])
def test_ptx_resolution(arch, key, monkeypatch, capsys):
    assert _resolve_device_for_arch(arch)[0] is GPUS[key]
    monkeypatch.setattr(cli, "load_target", lambda _: object())
    monkeypatch.setattr(ptx_verify, "verify_triton_kernel", lambda fn, **kw: {"gpu": kw["gpu"]})
    args = {"target": "demo:kernel", "arch": arch}
    assert mcp_server._execute_tool("proofline_verify_ptx", args)["gpu"] == key
    subcommands._cmd_verify_ptx(["demo:kernel", "--arch", arch, "--json"])
    assert json.loads(capsys.readouterr().out)["gpu"] == key


@pytest.fixture
def muse():
    return {
        "_name_or_path": "Muse-Glimmer-1.5-30B", "num_hidden_layers": 52,
        "hidden_size": 4096, "intermediate_size": 40960, "num_attention_heads": 32,
        "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 128000,
        "sliding_window": 2048, "layer_types": ["sliding_attention"] * 39 + ["full_attention"] * 13,
    }


@pytest.mark.parametrize("full", [13, 17, 0, 52])
def test_exact_window_allocation_and_decode(muse, full):
    # 17/52 cannot be recovered by rounding the period.
    muse["layer_types"] = ["sliding_attention"] * (52 - full) + ["full_attention"] * full
    cfg = load_hf_config(muse)
    assert (cfg.num_sliding_layers, cfg.num_full_layers) == (52 - full, full)
    r = analyze_llm_generation(cfg, "2xv100", prompt_len=32766, gen_len=2, batch_size=2, quant="nvfp4")
    unit = 2 * 8 * 128 * 2
    expected = unit * (full * 32768 + (52 - full) * 2048)
    assert r["kv_bytes_per_sequence"] == expected
    assert r["vram_kv_cache_GB"] == pytest.approx(2 * expected / 1e9)
    assert r["kv_bytes_per_token_retained"] == full * unit
    assert r["Q_kv_read_total_MB"] * 1e6 == pytest.approx(2 * (2 * expected - 3 * full * unit))
    if full < 52:
        assert expected < unit * 52 * 32768


def test_fit_kv_precision(muse, tmp_path, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(muse), encoding="utf8")
    for gpu, tag in [("2xv100", "FP16"), ("h100", "BF16")]:
        r = analyze_llm_generation(load_hf_config(muse), gpu, quant="nvfp4", gen_len=1)
        assert r["quant_label"] == "NVFP4/KV-" + tag
        subcommands._cmd_fit([str(path), "--gpu", gpu, "--quant", "nvfp4", "--gen-len", "2"])
        assert r["quant_label"] in capsys.readouterr().out
    forced = LLMQuantSpec("nvfp4", kv_dtype="bf16")
    assert forced.for_device(GPUS["v100"]).effective_kv_dtype == "bf16"


@pytest.mark.parametrize("dtype,b", [("fp16", 2), ("fp32", 4)])
def test_head_storage_and_reads(muse, dtype, b):
    cfg = load_hf_config(muse)
    q = LLMQuantSpec("nvfp4")
    packed, mixed = [analyze_llm_generation(cfg, GPUS["v100"], quant=spec, gen_len=1)
                     for spec in (q, replace(q, lm_head_dtype=dtype))]
    delta = cfg.vocab_size * cfg.d_model * (b - 0.5625)
    for key, scale in [("vram_weights_GB", 1e9), ("Q_weights_per_step_MB", 1e6), ("Q_prefill_MB", 1e6)]:
        assert (mixed[key] - packed[key]) * scale == pytest.approx(delta)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "int4", "w4a16", "w4a8", "fp8", "fp8_block", "mxfp8", "mxfp6"])
def test_software_dequant(muse, fmt):
    cfg = load_hf_config(muse)
    def run(gpu, length):
        return analyze_llm_generation(cfg, GPUS[gpu], prompt_len=length, gen_len=2, quant=fmt)

    r = run("v100", 1024)
    assert r["dequant_mode"] == "software" and "ESTIMATED" in r["dequant_overhead_note"]
    assert r["dequant_overhead_us"] > run("v100", 512)["dequant_overhead_us"] > 0
    assert r["T_prefill_us"] == pytest.approx(r["T_prefill_floor_us"] + r["dequant_overhead_us"])
    assert run("b200", 1024)["dequant_overhead_us"] == 0


@pytest.mark.parametrize("fmt,weight,act", [
    ("nvfp4", .5625, .5625), ("mxfp4", .53125, .53125), ("mxfp6", .78125, .78125),
    ("mxfp8", 1.03125, 1.03125), ("fp8", 1, 1), ("fp8_block", 1.03125, 1.03125),
    ("int4", .5, .5), ("int8", 1, 1), ("w4a16", .5, 2), ("w4a8", .5, 1),
    ("w8a16", 1, 2), ("fp16_accum", 2, 2), ("awq", .5, 2), ("nv_fp4", .5625, .5625),
])
def test_meter_storage_vs_execution(fmt, weight, act):
    model = torch.nn.Linear(32, 16, bias=False)
    r = analyze(model, (4, 32), GPUS["v100"], dtype=fmt)
    assert r["ok"], r["error"]
    assert r["trace_dtype"] == "float16" and model.weight.dtype == torch.float32
    assert r["dtype_key"] == {"awq": "w4a16", "nv_fp4": "nvfp4"}.get(fmt, fmt)
    for key in ("Q_fused_MB", "Q_unfused_MB", "Q_min_io_MB"):
        assert r[key] * 1e6 == pytest.approx(32 * 16 * weight + 4 * (32 + 16) * act)


def test_unknown_dtype():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        analyze(torch.nn.Identity(), (2, 4), GPUS["v100"], dtype="bogus_dtype")


@pytest.mark.parametrize("gpu", ["h100", "v100", "v100_measured"])
def test_stack_comparison(gpu):
    r = pl.compare_host_device_stacks(2, gpu, num_kernels_in_chain=4)
    json.dumps(r, allow_nan=False)
    assert r["kind"] == "host_device_stack_comparison"
    assert r["provenance"] == "ESTIMATED_WITH_CALIBRATION_ANCHORS"
    assert len(r["rows"]) == len(pl.HOST_LANGS) * len(pl.DEVICE_BACKENDS)
    assert r["recommended_stack"] == r["rows"][0]
    times = [x["total_wall_us"] for x in r["rows"] if x["feasible"]]
    assert times == sorted(times)
    rows = {x["host_lang"]: x for x in r["rows"] if x["device_backend"] == "cuda_cpp_cute"}
    wall = {h: row["total_wall_us"] for h, row in rows.items()}
    assert wall["cuda_graph"] < min(wall["cpp_aot"], wall["rust_aot"])
    assert max(wall["cpp_aot"], wall["rust_aot"]) < wall["python_eager"]
    assert wall["rust_aot"] == pytest.approx(wall["cpp_aot"], rel=.05)
    assert rows["pdl_graph"]["feasible"] == (gpu == "h100")
    if gpu == "h100":
        assert wall["pdl_graph"] < wall["cuda_graph"]
    if gpu == "v100_measured":
        assert rows["python_eager"]["dispatch_us_per_kernel"] == pytest.approx(10.09)
        assert rows["cuda_graph"]["dispatch_us_per_kernel"] == pytest.approx(1.69)
    assert "rust_aot" in pl.format_host_device_report(r)


def test_cpu_parity_and_dynamic_graph():
    r = pl.compare_host_device_stacks(1, static_shapes=False, is_compute_bound=False, work_bytes=1e6,
                                      stacks=[("cpp_aot", "cpu_c_simd"), ("rust_aot", "cpu_rust_simd"),
                                              ("cuda_graph", "triton")])
    c, rust, graph = r["rows"]
    assert not graph["feasible"]
    assert c["total_wall_us"] == pytest.approx(rust["total_wall_us"], rel=.05)


def test_lazy_api_and_mcp():
    code = """
import sys, time
start = time.perf_counter()
import proofline as pl
elapsed = time.perf_counter() - start
assert elapsed < .050, elapsed
assert not {'torch', 'numpy', 'sympy', 'z3'}.intersection(sys.modules)
assert 'proofline.kernel_forge' not in sys.modules
sys.modules['numpy'] = None
assert pl.format_host_device_report(pl.compare_host_device_stacks(1, 'v100'))
"""
    subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", code], check=True)
    response = mcp_server.handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert "proofline_solve" in {tool["name"] for tool in response["result"]["tools"]}
