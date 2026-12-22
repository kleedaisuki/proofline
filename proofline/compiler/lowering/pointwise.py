"""Pointwise for fx_triton_codegen."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from proofline.compiler.lowering.expressions import _triton_pointwise_expr
from proofline.compiler.lowering.types import _next_pow2, _prod, _safe_ident
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def _emit_pointwise_dag_kernel(
    group: Mapping[str, Any],
    kernel_id: str,
    dev: GPU,
    prec: Mapping[str, Any],
) -> dict[str, Any]:
    import torch.fx as fx

    shape = tuple(int(d) for d in group["shape"])
    last_dim = int(shape[-1]) if shape else 1
    n_elem = _prod(shape) if shape else 1
    block_size = min(1024, max(64, _next_pow2(min(n_elem, 1024))))
    num_warps = 4 if block_size <= 512 else 8
    fast_sfu = bool(prec["fast_math_sfu"])
    eff_dtype = str(prec["dtype"])
    cap = get_arch_capability(dev)

    ext_inputs: list[tuple[Any, str]] = list(group["ext_inputs"])
    out_nodes: list[Any] = list(group["out_nodes"])
    ordered: list[Any] = list(group["nodes"])
    pw_descs: Mapping[Any, Mapping[str, Any]] = group["pw_descs"]

    in_var_map: dict[Any, str] = {}
    sig_in_ptrs: list[str] = []
    l_in_args: list[str] = []
    load_lines: list[str] = []

    for i, (inp, bcast) in enumerate(ext_inputs):
        pname = f"in{i}"
        vname = f"v_{pname}"
        in_var_map[inp] = vname
        sig_in_ptrs.append(f"{pname}_ptr")
        l_in_args.append(f"{pname}: torch.Tensor")
        if bcast == "same":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + offs, mask=mask, other=0.0).to(tl.float32)")
        elif bcast == "last_dim":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + (offs % LAST_DIM), mask=mask, other=0.0).to(tl.float32)")
        elif bcast == "row":
            load_lines.append(f"    {vname} = tl.load({pname}_ptr + (offs // LAST_DIM), mask=mask, other=0.0).to(tl.float32)")
        else:
            load_lines.append(f"    {vname} = tl.load({pname}_ptr).to(tl.float32)")

    sig_out_ptrs = [f"out{i}_ptr" for i in range(len(out_nodes))]

    def _ref(arg: Any) -> str:
        if isinstance(arg, fx.Node):
            return in_var_map[arg]
        return repr(float(arg))

    compute_lines: list[str] = []
    for n in ordered:
        desc = pw_descs[n]
        vout = _safe_ident(n.name, prefix="t_")
        if desc["kind"] == "binary":
            expr = _triton_pointwise_expr(desc, _ref(desc["lhs"]), _ref(desc["rhs"]), fast_math_sfu=fast_sfu)
        else:
            expr = _triton_pointwise_expr(desc, _ref(desc["x"]), fast_math_sfu=fast_sfu)
        compute_lines.append(f"    {vout} = {expr}  # {desc['op']}")
        in_var_map[n] = vout

    store_lines = [
        f"    tl.store(out{i}_ptr + offs, {in_var_map[on]}.to(out{i}_ptr.dtype.element_ty), mask=mask)"
        for i, on in enumerate(out_nodes)
    ]

    kfn = f"{kernel_id}_kernel"
    lfn = f"launch_{kernel_id}"
    all_ptrs = sig_in_ptrs + sig_out_ptrs
    kernel_str = (
        f"@triton.jit\n"
        f"def {kfn}(\n"
        f"    {', '.join(all_ptrs)},\n"
        f"    n_elements,\n"
        f"    LAST_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,\n"
        f"):\n"
        f"    # Fused pointwise DAG ({len(ordered)} ops -> 1 kernel, 0 intermediate HBM | fast_math_sfu={fast_sfu} | arch={cap.arch} | dtype={eff_dtype})\n"
        "    pid = tl.program_id(0)\n"
        "    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
        "    mask = offs < n_elements\n"
        + "\n".join(load_lines)
        + "\n"
        + "\n".join(compute_lines)
        + "\n"
        + "\n".join(store_lines)
        + "\n"
    )

    # Launcher
    same_ref = next((f"in{i}" for i, (_, b) in enumerate(ext_inputs) if b == "same"), None)
    meta_ref = same_ref if same_ref is not None else ("in0" if ext_inputs else None)
    l_body: list[str] = []
    call_in: list[str] = []
    for i, (_, _) in enumerate(ext_inputs):
        l_body.append(f"    in{i}_c = in{i}.reshape(-1).contiguous()")
        call_in.append(f"in{i}_c")
    if same_ref is not None:
        l_body.append(f"    out_shape = {same_ref}.shape")
    else:
        l_body.append(f"    out_shape = {shape!r}")
    if meta_ref is not None:
        l_body.append(f"    out_dtype = {meta_ref}.dtype")
        l_body.append(f"    out_dev = {meta_ref}.device")
    else:
        l_body.append("    out_dtype = torch.float32")
        l_body.append("    out_dev = 'cuda'")
    l_body.append("    n_elements = 1")
    l_body.append("    for _d in out_shape:")
    l_body.append("        n_elements *= int(_d)")
    call_out: list[str] = []
    for i in range(len(out_nodes)):
        l_body.append(f"    out{i} = torch.empty(out_shape, device=out_dev, dtype=out_dtype)")
        call_out.append(f"out{i}")
    l_body.extend(
        [
            f"    grid = (triton.cdiv(n_elements, {block_size}),)",
            f"    {kfn}[grid](",
            f"        {', '.join(call_in + call_out)},",
            "        n_elements,",
            f"        LAST_DIM={last_dim}, BLOCK_SIZE={block_size}, num_warps={num_warps},",
            "    )",
        ]
    )
    if len(out_nodes) == 1:
        l_body.append("    return out0")
    else:
        l_body.append("    return (" + ", ".join(call_out) + ")")

    launcher_str = f"def {lfn}({', '.join(l_in_args)}):\n" + "\n".join(l_body) + "\n"
    header = (
        f'"""Proofline FX->Triton Fused Pointwise DAG ({kernel_id} | ops={len(ordered)} | shape={shape} | arch={cap.arch})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
    )
    return {
        "standalone_code": header + kernel_str + "\n" + launcher_str,
        "kernel_and_launcher_code": kernel_str + "\n" + launcher_str,
        "launcher_name": lfn,
        "ext_inputs": ext_inputs,
        "out_nodes": out_nodes,
    }
