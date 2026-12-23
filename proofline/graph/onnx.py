"""ONNX protobuf reader and graph lowering without a framework runtime."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod as _prod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.config import Catalog, settings
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, dtype_bytes, parse_device_spec

if TYPE_CHECKING:
    from proofline.engine.expression import Expression


def _pb_read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7
        if shift > 70:
            raise ValueError("malformed protobuf varint")
    raise ValueError("truncated protobuf varint")


def _pb_iter_fields(buf: memoryview) -> list[tuple[int, int, Any]]:
    pos = 0
    n = len(buf)
    out: list[tuple[int, int, Any]] = []
    while pos < n:
        tag, pos = _pb_read_varint(buf, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos)
            out.append((field_no, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("truncated 64-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 8])))
            pos += 8
        elif wire_type == 2:
            ln, pos = _pb_read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("truncated length-delimited protobuf field")
            out.append((field_no, wire_type, buf[pos : pos + ln]))
            pos += ln
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("truncated 32-bit protobuf field")
            out.append((field_no, wire_type, bytes(buf[pos : pos + 4])))
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
    return out


_ONNX_DTYPE_BYTES = {
    1: 4.0,  # FLOAT
    2: 1.0,  # UINT8
    3: 1.0,  # INT8
    5: 2.0,  # INT16
    6: 4.0,  # INT32
    7: 8.0,  # INT64
    10: 2.0,  # FLOAT16
    11: 8.0,  # DOUBLE
    16: 2.0,  # BFLOAT16
    17: 1.0,  # FLOAT8E4M3FN
    19: 1.0,  # FLOAT8E5M2
}


def _pb_parse_tensor_shape(buf: memoryview, batch_fallback: int = 1) -> tuple[int, ...]:
    dims: list[int] = []
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:  # Dimension
            dim_v = batch_fallback if not dims else 1
            for dfno, dwtype, dval in _pb_iter_fields(val):
                if dfno == 1 and dwtype == 0:  # dim_value
                    dim_v = max(1, int(dval))
            dims.append(dim_v)
    return tuple(dims)


def _pb_parse_value_info(
    buf: memoryview, batch_fallback: int = 1
) -> tuple[str, tuple[int, ...], float]:
    name = ""
    shape: tuple[int, ...] = ()
    elem_bytes = 4.0
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 2 and wtype == 2:  # TypeProto
            for tfno, twtype, tval in _pb_iter_fields(val):
                if tfno == 1 and twtype == 2:  # TensorTypeProto
                    for ttfno, ttwtype, ttval in _pb_iter_fields(tval):
                        if ttfno == 1 and ttwtype == 0:
                            elem_bytes = _ONNX_DTYPE_BYTES.get(int(ttval), 4.0)
                        elif ttfno == 2 and ttwtype == 2:
                            shape = _pb_parse_tensor_shape(ttval, batch_fallback=batch_fallback)
    return name, shape, elem_bytes


def _pb_parse_initializer(buf: memoryview) -> tuple[str, tuple[int, ...], float]:
    dims: list[int] = []
    dtype_id = 1
    name = ""
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 0:
            dims.append(max(1, int(val)))
        elif fno == 1 and wtype == 2:
            # Packed repeated int64 dims
            p = 0
            while p < len(val):
                d, p = _pb_read_varint(val, p)
                dims.append(max(1, int(d)))
        elif fno == 2 and wtype == 0:
            dtype_id = int(val)
        elif fno == 8 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
    return name, tuple(dims), _ONNX_DTYPE_BYTES.get(dtype_id, 4.0)


def _pb_parse_node(buf: memoryview) -> dict[str, Any]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    attrs: dict[str, Any] = {}
    for fno, wtype, val in _pb_iter_fields(buf):
        if fno == 1 and wtype == 2:
            inputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 2 and wtype == 2:
            outputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif fno == 3 and wtype == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 4 and wtype == 2:
            op_type = bytes(val).decode("utf-8", errors="replace")
        elif fno == 5 and wtype == 2:
            a_name = ""
            a_int = None
            a_ints: list[int] = []
            for afno, awtype, aval in _pb_iter_fields(val):
                if afno == 1 and awtype == 2:
                    a_name = bytes(aval).decode("utf-8", errors="replace")
                elif afno == 3 and awtype == 0:
                    a_int = int(aval)
                elif afno == 4 and awtype == 2:
                    a_int = bytes(aval).decode("utf-8", errors="replace")
                # AttributeProto.ints is field 8; field 7 holds repeated floats.
                elif afno == 8 and awtype == 0:
                    a_ints.append(int(aval))
                elif afno == 8 and awtype == 2:
                    p = 0
                    while p < len(aval):
                        iv, p = _pb_read_varint(aval, p)
                        a_ints.append(int(iv))
            if a_name:
                attrs[a_name] = a_ints if a_ints else a_int
    return {
        "name": name or op_type,
        "op_type": op_type,
        "inputs": inputs,
        "outputs": outputs,
        "attrs": attrs,
    }


def inspect_onnx_file(path: str | Path, *, batch_override: int = 1) -> dict[str, Any]:
    """Parse an `.onnx` model file with pure stdlib protobuf decoding (zero `onnx` package required)."""
    raw = Path(path).read_bytes()
    mv = memoryview(raw)
    ir_version = 0
    producer = ""
    graph_buf: memoryview | None = None
    for fno, wtype, val in _pb_iter_fields(mv):
        if fno == 1 and wtype == 0:
            ir_version = int(val)
        elif fno == 2 and wtype == 2:
            producer = bytes(val).decode("utf-8", errors="replace")
        elif fno == 7 and wtype == 2:
            graph_buf = val
    if graph_buf is None:
        raise ValueError(f"ONNX file {path} contains no GraphProto (field 7)")

    nodes: list[dict[str, Any]] = []
    graph_name = Path(path).stem
    initializers: dict[str, tuple[tuple[int, ...], float]] = {}
    inputs: dict[str, tuple[tuple[int, ...], float]] = {}
    outputs: dict[str, tuple[tuple[int, ...], float]] = {}
    value_infos: dict[str, tuple[tuple[int, ...], float]] = {}

    for fno, wtype, val in _pb_iter_fields(graph_buf):
        if fno == 1 and wtype == 2:
            nodes.append(_pb_parse_node(val))
        elif fno == 2 and wtype == 2:
            graph_name = bytes(val).decode("utf-8", errors="replace")
        elif fno == 5 and wtype == 2:
            nm, sh, eb = _pb_parse_initializer(val)
            if nm:
                initializers[nm] = (sh, eb)
        elif fno == 11 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                inputs[nm] = (sh, eb)
        elif fno == 12 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                outputs[nm] = (sh, eb)
        elif fno == 13 and wtype == 2:
            nm, sh, eb = _pb_parse_value_info(val, batch_fallback=batch_override)
            if nm:
                value_infos[nm] = (sh, eb)

    # Remove initializers listed in graph inputs (legacy ONNX IR <= 3 style)
    act_inputs = {k: v for k, v in inputs.items() if k not in initializers}
    total_params = sum(_prod(sh) for sh, _ in initializers.values())
    total_param_bytes = sum(int(round(_prod(sh) * eb)) for sh, eb in initializers.values())
    op_hist: dict[str, int] = {}
    for nd in nodes:
        ot = nd["op_type"]
        op_hist[ot] = op_hist.get(ot, 0) + 1

    return {
        "path": str(path),
        "graph_name": graph_name,
        "ir_version": ir_version,
        "producer": producer,
        "n_nodes": len(nodes),
        "n_initializers": len(initializers),
        "total_params": total_params,
        "total_param_bytes": total_param_bytes,
        "inputs": {k: list(v[0]) for k, v in act_inputs.items()},
        "outputs": {k: list(v[0]) for k, v in outputs.items()},
        "op_histogram": op_hist,
        "_nodes": nodes,
        "_initializers": initializers,
        "_value_shapes": {**initializers, **inputs, **value_infos, **outputs},
    }


_DIMENSIONS: tuple[str, ...] = (
    "elements",
    "M",
    "N",
    "K",
    "batch",
    "sequence",
    "width",
    "input_spatial",
)


@dataclass(frozen=True)
class _Operator:
    kind: str
    shape: str
    work: Expression
    dx_ratio: float
    dw_ratio: float
    save_output: bool
    store_ratio: float
    remat_ratio: float
    weight_index: int


def _operator(name: str, row: Mapping[str, Any]) -> _Operator:
    from proofline.engine import compile_expression

    args: dict[str, Any] = dict(row)
    args["work"] = compile_expression(args["work"], _DIMENSIONS)
    op: _Operator = _Operator(**args)
    if not isinstance(op.kind, str) or not op.kind.strip():
        raise ValueError("expected a nonempty kind")
    if op.shape not in ("direct", "matmul", "conv", "conv_transpose"):
        raise ValueError(f"unknown shape rule {op.shape!r}")
    if type(op.weight_index) is not int or op.weight_index < 0:
        raise ValueError("expected nonnegative weight_index")
    if not isinstance(op.save_output, bool):
        raise ValueError("expected boolean save_output")
    for field in ("dx_ratio", "dw_ratio", "store_ratio", "remat_ratio"):
        ratio: Any = row[field]
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0:
            raise ValueError(f"{field} must be a nonnegative finite number")
    return op


_OPERATORS: Catalog[_Operator] = Catalog("onnx", _operator)


def _convolution(
    x: tuple[int, ...],
    w: tuple[int, ...],
    attrs: Mapping[str, Any],
    transpose: bool,
) -> tuple[int, ...]:
    """Infer spatial sizes only for intermediate values missing ONNX ValueInfo."""
    rank: int = len(x) - 2
    groups: int = max(1, int(attrs.get("group", 1)))
    channels: int = w[1] * groups if transpose else w[0]
    if transpose and attrs.get("output_shape"):
        return (x[0], channels, *attrs["output_shape"])
    strides: list[int] = attrs.get("strides") or [1] * rank
    dilation: list[int] = attrs.get("dilations") or [1] * rank
    pads: list[int] = attrs.get("pads") or [0] * (2 * rank)
    extra: list[int] = attrs.get("output_padding") or [0] * rank
    if len(strides) != rank or len(dilation) != rank or len(pads) != 2 * rank or len(extra) != rank:
        raise ValueError(f"convolution attributes must match spatial rank {rank}")
    dims: list[int] = [x[0], channels]
    for i, size in enumerate(x[2:]):
        step: int = max(1, strides[i])
        kernel: int = (w[i + 2] - 1) * dilation[i] + 1
        padding: int = pads[i] + pads[i + rank]
        if attrs.get("auto_pad") in ("SAME_UPPER", "SAME_LOWER"):
            dim: int = size * step if transpose else (size + step - 1) // step
        elif transpose:
            dim = step * (size - 1) + extra[i] + kernel - padding
        else:
            dim = (size + padding - kernel) // step + 1
        dims.append(max(1, dim))
    return tuple(dims)


def _dimensions(
    op: _Operator,
    inputs: list[tuple[int, ...]],
    output: tuple[int, ...],
    attrs: Mapping[str, Any],
) -> tuple[tuple[int, ...], dict[str, int], tuple[int, ...]]:
    x: tuple[int, ...] = inputs[0] if inputs else ()
    w: tuple[int, ...] = inputs[op.weight_index] if op.weight_index < len(inputs) else ()
    meta: dict[str, int] = {}
    if op.shape == "matmul" and x and w:
        lhs: tuple[int, ...] = (1, *x) if len(x) == 1 else x
        rhs: tuple[int, ...] = (*w, 1) if len(w) == 1 else w
        m, k = lhs[-2:] if not attrs.get("transA") else lhs[-2:][::-1]
        n: int = rhs[-2] if attrs.get("transB") else rhs[-1]
        # Batch axes broadcast independently of the trailing matrix dimensions.
        rank: int = max(len(lhs), len(rhs)) - 2
        axes: tuple[int, ...] = tuple(
            max(a, b)
            for a, b in zip(
                (1,) * (rank + 2 - len(lhs)) + lhs[:-2],
                (1,) * (rank + 2 - len(rhs)) + rhs[:-2],
            )
        )
        meta = {"M": _prod(axes) * m, "N": n, "K": k}
        if not output:
            output = axes + ((m,) if len(x) > 1 else ()) + ((n,) if len(w) > 1 else ())
    elif op.shape in ("conv", "conv_transpose") and len(x) >= 3 and len(x) == len(w):
        groups: int = max(1, int(attrs.get("group", 1)))
        output = output or _convolution(x, w, attrs, op.shape == "conv_transpose")
        if len(output) >= 2:
            meta = {
                "M": output[0] * _prod(output[2:]),
                "N": output[1],
                "K": (x[1] // groups) * _prod(w[2:]),
            }
    elif not output:
        output = x
    batch: int = x[0] if len(x) >= 3 else 1
    sequence: int = x[-2] if len(x) >= 2 else 1
    width: int = x[-1] if x else 1
    dimensions: tuple[int, ...] = (
        _prod(output),
        meta.get("M", 0),
        meta.get("N", 0),
        meta.get("K", 0),
        batch,
        sequence,
        width,
        _prod(x[2:]),
    )
    return output, meta, dimensions


def analyze_onnx_file(
    path: str | Path,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
    batch_override: int = 1,
    phase: str = "forward",
) -> dict[str, Any]:
    """Trace an `.onnx` model into a `ComputeDAG` and compute Roofline + 5-wall microarch bounds (zero GPU)."""
    from proofline.graph.autodiff_bounds import ComputeDAG, OpNode, evaluate_dag_bounds
    from proofline.hardware.microarch import evaluate_microarch_dag

    if dtype is None:
        dtype = settings("analysis")["dtype"]
    device: GPU = parse_device_spec(gpu if gpu is not None else settings("analysis")["gpu"])[0]

    info = inspect_onnx_file(path, batch_override=batch_override)
    shapes: dict[str, tuple[tuple[int, ...], float]] = dict(info["_value_shapes"])
    inits = info["_initializers"]
    b_dt = float(dtype_bytes(dtype))

    op_nodes: list[OpNode] = []
    producer_of: dict[str, int] = {}
    n_views = 0

    estimated: dict[str, str] = {}
    for nd in info["_nodes"]:
        ot = str(nd["op_type"])
        in_names = [x for x in nd["inputs"] if x]
        out_names = [x for x in nd["outputs"] if x]
        attrs = nd["attrs"]

        if ot in _OPERATORS:
            op: _Operator = _OPERATORS[ot]
        else:
            op = _OPERATORS["default"]
            estimated[ot] = "onnx.default"
        if op.kind == "view":
            n_views += 1
            if in_names and in_names[0] in shapes and out_names:
                out_sh = shapes.get(out_names[0], shapes[in_names[0]])
                shapes[out_names[0]] = out_sh
                if in_names[0] in producer_of:
                    producer_of[out_names[0]] = producer_of[in_names[0]]
            continue

        in_shapes = [shapes.get(nm, ((1,), b_dt))[0] for nm in in_names]
        # Shape propagation fallback when intermediate ValueInfo is missing
        out_sh = shapes.get(out_names[0], ((), b_dt))[0] if out_names else ()
        out_sh, op_meta, dimensions = _dimensions(op, in_shapes, out_sh, attrs)
        flops: float = op.work.evaluate(dimensions)
        if not math.isfinite(flops) or flops < 0:
            raise ValueError(f"onnx.{ot}: invalid work {flops} for {dimensions}")
        if out_names and out_sh:
            shapes[out_names[0]] = (out_sh, b_dt)

        in_bytes = 0.0
        param_bytes = 0.0
        for nm in in_names:
            sh_i, _eb = shapes.get(nm, ((1,), b_dt))
            nb = float(_prod(sh_i)) * b_dt
            if nm in inits:
                param_bytes += nb
            else:
                in_bytes += nb
        out_bytes = float(_prod(out_sh)) * b_dt if out_sh else 0.0

        preds = tuple(sorted({producer_of[nm] for nm in in_names if nm in producer_of}))
        node_id = len(op_nodes)
        q_fwd = in_bytes + param_bytes + out_bytes
        act_save: float = out_bytes if op.save_output else 0.0
        op_nodes.append(
            OpNode(
                id=node_id,
                name=f"onnx.{ot}",
                kind=op.kind,
                W_fwd=flops,
                W_bwd_dx=flops * op.dx_ratio,
                W_bwd_dw=flops * op.dw_ratio if param_bytes > 0 else 0.0,
                Q_fwd=q_fwd,
                Q_bwd_store=q_fwd * op.store_ratio,
                Q_bwd_remat=q_fwd * op.remat_ratio,
                act_save_bytes=act_save,
                parents=preds,
                attrs=op_meta,
            )
        )
        for nm in out_names:
            producer_of[nm] = node_id

    dag = ComputeDAG(
        name=info["graph_name"],
        dtype=dtype,
        nodes=op_nodes,
        input_bytes=sum(float(_prod(sh)) * b_dt for sh in info["inputs"].values()),
        output_bytes=sum(float(_prod(sh)) * b_dt for sh in info["outputs"].values()),
        param_bytes=float(info["total_params"]) * b_dt,
    )
    ev_phase: str = Phase.parse(phase).value
    bnds = evaluate_dag_bounds(dag, device, phase=ev_phase)
    uarch = evaluate_microarch_dag(dag, device, phase=ev_phase)
    return {
        "model": info["graph_name"],
        "format": "onnx",
        "device": device.name,
        "dtype": dtype,
        "n_nodes": info["n_nodes"],
        "n_compute_nodes": len(op_nodes),
        "n_view_nodes": n_views,
        "total_params": info["total_params"],
        "inputs": info["inputs"],
        "outputs": info["outputs"],
        "op_histogram": info["op_histogram"],
        "W_GFLOP": round(float(bnds["W_tot_GFLOP"]), 4),
        "Q_min_MB": round(float(bnds["Q_min_io_MB"]), 4),
        "T_abs_floor_us": round(float(bnds["T_abs_floor_us"]), 3),
        "T_microarch_us": round(float(uarch["T_microarch_floor_us"]), 3),
        "wave_efficiency": round(float(uarch["wave_efficiency"]), 4),
        "dominant_wall": uarch["dominant_wall"],
        "fits_vram": bool(uarch["fits_in_vram"]),
        "dag": dag,
        "auto_inferred_ops": estimated,
        "runtime_caveats": [
            f"ONNX operator {name} estimated with the default cost rule." for name in estimated
        ],
    }
