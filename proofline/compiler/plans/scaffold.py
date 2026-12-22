"""Emit autotune and parity scaffolds for a selected plan."""

from __future__ import annotations

import re
from typing import Any

from proofline.compiler.plans.policy import current_policy
from proofline.hardware.devices import GPU


def _sanitize_comment_line(text: Any) -> str:
    """Strip newlines and control chars so untrusted metadata cannot break out of generated Python comments."""
    s = re.sub(r"[\r\n\x00-\x1f\x7f]+", " ", str(text))
    return s.strip()[:200]


def _emit_triton_autotune_scaffold(
    gemm_plan: dict[str, Any],
    device: GPU,
    dtype: str,
    *,
    include_backward: bool = False,
) -> str:
    """Emit a safe, contract-matched `@triton.autotune` config list + IEEE FP32 parity/benchmark harness."""
    prob = gemm_plan["problem"]
    batch = int(prob["batch"])
    m, n, k = int(prob["M"]), int(prob["N"]), int(prob["K"])
    configs = gemm_plan.get("triton_autotune_configs") or []
    cfg_lines: list[str] = []
    for cfg in configs[: current_policy().search.scaffold_candidates]:
        bm = int(cfg["BLOCK_SIZE_M"])
        bn = int(cfg["BLOCK_SIZE_N"])
        bk = int(cfg["BLOCK_SIZE_K"])
        gm = int(cfg.get("GROUP_SIZE_M", 1))
        sk = int(cfg.get("SPLIT_K", 1))
        st = int(cfg.get("num_stages", 3))
        nw = int(cfg.get("num_warps", 4))
        cfg_lines.append(
            f"    triton.Config({{'BLOCK_SIZE_M': {bm}, 'BLOCK_SIZE_N': {bn}, 'BLOCK_SIZE_K': {bk}, "
            f"'GROUP_SIZE_M': {gm}, 'SPLIT_K': {sk}}}, num_stages={st}, num_warps={nw}),"
        )
    cfg_block = "\n".join(cfg_lines) if cfg_lines else "    # No feasible Triton config under device SMEM/reg cap"

    dt_low = str(dtype).strip().lower()
    dtype_map = {
        "bf16": ("torch.bfloat16", "2e-2", "2e-2"),
        "bfloat16": ("torch.bfloat16", "2e-2", "2e-2"),
        "fp16": ("torch.float16", "1e-2", "1e-2"),
        "float16": ("torch.float16", "1e-2", "1e-2"),
        "fp32": ("torch.float32", "1e-4", "1e-5"),
        "float32": ("torch.float32", "1e-4", "1e-5"),
        "tf32": ("torch.float32", "1e-2", "1e-2"),
    }
    if dt_low not in dtype_map:
        raise ValueError(f"Triton scaffold does not support dtype={dtype!r}; supported: {sorted(dtype_map)}")
    torch_dt, def_rtol, def_atol = dtype_map[dt_low]
    use_tf32_flag = "True" if dt_low == "tf32" else "False"

    ep_ops = list((gemm_plan.get("epilogue_fusion") or {}).get("ops") or ())
    ep_comment = (
        f"# Epilogue candidates (implement in BOTH ref and custom_fn if fused): {_sanitize_comment_line(ep_ops)}\n"
        if ep_ops
        else ""
    )
    phase_comment = (
        "# Scope: FORWARD GEMM parity/benchmark only; for training, run autograd backward gradcheck separately.\n"
        if include_backward
        else "# Scope: Forward GEMM kernel parity (against strict IEEE FP32 reference) and idle-GPU timing.\n"
    )
    shape_a = f"({batch}, {m}, {k})" if batch > 1 else f"({m}, {k})"
    shape_b = f"({batch}, {k}, {n})" if batch > 1 else f"({k}, {n})"
    ref_call_views = (
        "torch.bmm(a.view_as(a), b.view_as(b))" if batch > 1 else "torch.matmul(a.view_as(a), b.view_as(b))"
    )
    ref_fp32_call = "torch.bmm(a.float(), b.float())" if batch > 1 else "torch.matmul(a.float(), b.float())"

    safe_tgt = _sanitize_comment_line(gemm_plan.get("target", "gemm"))
    safe_dev = _sanitize_comment_line(device.name)
    safe_arch = _sanitize_comment_line(gemm_plan.get("arch", device.arch))
    safe_isa = _sanitize_comment_line(gemm_plan.get("pipeline_isa_note", ""))

    return (
        f"# Proofline Narrowed Triton Autotune Space & Forward Verification Harness\n"
        f"# Target: {safe_tgt} A{shape_a} x B{shape_b} ({_sanitize_comment_line(dt_low)}) on {safe_dev} ({safe_arch})\n"
        f"# ISA: {safe_isa}\n"
        f"{phase_comment}"
        f"{ep_comment}"
        f"# Note: Compares custom_fn against strict IEEE FP32 reference (TF32 disabled for ref) before benchmarking.\n"
        f"import math\n"
        f"import torch\n"
        f"import triton\n\n"
        f"PROOFLINE_AUTOTUNE_CONFIGS = [\n"
        f"{cfg_block}\n"
        f"]\n\n"
        f"def verify_and_benchmark(custom_fn, rtol={def_rtol}, atol={def_atol}, seed=0, n_parity_trials=3):\n"
        f'    """Verify forward numerical parity against strict IEEE FP32 PyTorch reference and benchmark on an idle GPU."""\n'
        f"    if not torch.cuda.is_available():\n"
        f"        raise RuntimeError('Run parity/benchmark on target GPU')\n"
        f"    expected_output_dtype = {torch_dt}\n"
        f"    orig_tf32 = torch.backends.cuda.matmul.allow_tf32\n"
        f"    orig_prec = torch.get_float32_matmul_precision()\n"
        f"    try:\n"
        f"        with torch.autocast(device_type='cuda', enabled=False):\n"
        f"            for trial in range(max(1, int(n_parity_trials))):\n"
        f"                g = torch.Generator(device='cuda').manual_seed(int(seed) + trial)\n"
        f"                a = torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"                b = torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g)\n"
        f"                a_snap = a.detach().clone()\n"
        f"                b_snap = b.detach().clone()\n"
        f"                torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"                torch.set_float32_matmul_precision('highest')\n"
        f"                ref_fp32 = {ref_fp32_call}\n"
        f"                torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"                torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"                out = custom_fn(a, b)\n"
        f"                if not (bool(torch.equal(a, a_snap)) and bool(torch.equal(b, b_snap))):\n"
        f"                    raise AssertionError('custom_fn mutated input tensors in-place during parity check')\n"
        f"                if out.dtype != expected_output_dtype:\n"
        f"                    raise AssertionError(f'Output dtype mismatch: {{out.dtype}} vs {{expected_output_dtype}}')\n"
        f"                if out.device != a.device:\n"
        f"                    raise AssertionError(f'Output device mismatch: {{out.device}} vs {{a.device}}')\n"
        f"                if out.shape != ref_fp32.shape:\n"
        f"                    raise AssertionError(f'Shape mismatch: {{out.shape}} vs {{ref_fp32.shape}}')\n"
        f"                if not bool(torch.isfinite(out).all()):\n"
        f"                    raise AssertionError('Non-finite output detected in custom_fn')\n"
        f"                torch.testing.assert_close(out.float(), ref_fp32, rtol=rtol, atol=atol)\n"
        f"            g_bench = torch.Generator(device='cuda').manual_seed(int(seed) + max(1, int(n_parity_trials)))\n"
        f"            a = torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g_bench)\n"
        f"            b = torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g_bench)\n"
        f"            a_bench_snap = a.detach().clone()\n"
        f"            b_bench_snap = b.detach().clone()\n"
        f"            t_ref = float(triton.testing.do_bench(lambda: {ref_call_views}))\n"
        f"            t_custom = float(triton.testing.do_bench(lambda: custom_fn(a.view_as(a), b.view_as(b))))\n"
        f"            if not (bool(torch.equal(a, a_bench_snap)) and bool(torch.equal(b, b_bench_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during benchmark')\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"            torch.set_float32_matmul_precision('highest')\n"
        f"            ref_bench_fp32 = {ref_fp32_call}\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"            torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"            bench_out = custom_fn(a, b)\n"
        f"            bench_out_2 = custom_fn(a, b)\n"
        f"            _in_storage_ptrs = {{a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()}}\n"
        f"            if bench_out is bench_out_2 or bench_out.data_ptr() == bench_out_2.data_ptr() or bench_out.untyped_storage().data_ptr() == bench_out_2.untyped_storage().data_ptr():\n"
        f"                raise AssertionError('custom_fn returned cached/aliased tensor storage across consecutive calls')\n"
        f"            if bench_out.untyped_storage().data_ptr() in _in_storage_ptrs or bench_out_2.untyped_storage().data_ptr() in _in_storage_ptrs:\n"
        f"                raise AssertionError('custom_fn returned output aliasing input tensor storage')\n"
        f"            if not (bool(torch.equal(a, a_bench_snap)) and bool(torch.equal(b, b_bench_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during post-benchmark verification')\n"
        f"            for _bout in (bench_out, bench_out_2):\n"
        f"                if _bout.dtype != expected_output_dtype:\n"
        f"                    raise AssertionError(f'Benchmark output dtype mismatch: {{_bout.dtype}} vs {{expected_output_dtype}}')\n"
        f"                if _bout.device != a.device:\n"
        f"                    raise AssertionError(f'Benchmark output device mismatch: {{_bout.device}} vs {{a.device}}')\n"
        f"                if _bout.shape != ref_bench_fp32.shape:\n"
        f"                    raise AssertionError(f'Benchmark output shape mismatch: {{_bout.shape}} vs {{ref_bench_fp32.shape}}')\n"
        f"                if not bool(torch.isfinite(_bout).all()):\n"
        f"                    raise AssertionError('Non-finite output detected in custom_fn during benchmark')\n"
        f"                torch.testing.assert_close(_bout.float(), ref_bench_fp32, rtol=rtol, atol=atol)\n"
        f"            g_alt = torch.Generator(device='cuda').manual_seed(int(seed) + max(1, int(n_parity_trials)) + 1)\n"
        f"            a.copy_(torch.randn({shape_a}, device='cuda', dtype={torch_dt}, generator=g_alt))\n"
        f"            b.copy_(torch.randn({shape_b}, device='cuda', dtype={torch_dt}, generator=g_alt))\n"
        f"            a_alt_snap = a.detach().clone()\n"
        f"            b_alt_snap = b.detach().clone()\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = False\n"
        f"            torch.set_float32_matmul_precision('highest')\n"
        f"            ref_alt_fp32 = {ref_fp32_call}\n"
        f"            torch.backends.cuda.matmul.allow_tf32 = {use_tf32_flag}\n"
        f"            torch.set_float32_matmul_precision('high' if {use_tf32_flag} else 'highest')\n"
        f"            alt_out = custom_fn(a, b)\n"
        f"            _prior_ptrs = _in_storage_ptrs | {{bench_out.untyped_storage().data_ptr(), bench_out_2.untyped_storage().data_ptr()}}\n"
        f"            if alt_out is bench_out or alt_out is bench_out_2 or alt_out.untyped_storage().data_ptr() in _prior_ptrs:\n"
        f"                raise AssertionError('custom_fn reused prior output or input tensor storage across alternate-input call')\n"
        f"            if not (bool(torch.equal(a, a_alt_snap)) and bool(torch.equal(b, b_alt_snap))):\n"
        f"                raise AssertionError('custom_fn mutated input tensors in-place during alternate-input verification')\n"
        f"            if alt_out.dtype != expected_output_dtype:\n"
        f"                raise AssertionError(f'Alternate output dtype mismatch: {{alt_out.dtype}} vs {{expected_output_dtype}}')\n"
        f"            if alt_out.device != a.device:\n"
        f"                raise AssertionError(f'Alternate output device mismatch: {{alt_out.device}} vs {{a.device}}')\n"
        f"            if alt_out.shape != ref_alt_fp32.shape:\n"
        f"                raise AssertionError(f'Alternate output shape mismatch: {{alt_out.shape}} vs {{ref_alt_fp32.shape}}')\n"
        f"            if not bool(torch.isfinite(alt_out).all()):\n"
        f"                raise AssertionError('Non-finite output detected in custom_fn on alternate input')\n"
        f"            torch.testing.assert_close(alt_out.float(), ref_alt_fp32, rtol=rtol, atol=atol)\n"
        f"        if not (math.isfinite(t_ref) and math.isfinite(t_custom) and t_ref > 0.0 and t_custom > 0.0):\n"
        f"            raise RuntimeError(f'Invalid non-positive or non-finite timing: ref={{t_ref}}, custom={{t_custom}}')\n"
        f"        return {{'scope': 'forward_only', 'ref_ms': t_ref, 'custom_ms': t_custom, 'speedup_x': t_ref / t_custom}}\n"
        f"    finally:\n"
        f"        torch.set_float32_matmul_precision(orig_prec)\n"
        f"        torch.backends.cuda.matmul.allow_tf32 = orig_tf32\n"
    )
