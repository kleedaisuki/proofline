"""Operator changes go through the same file reader and native engine as a CLI check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import analyze_onnx_file
from proofline.config import ConfigError, use_config

# Encoded by ONNX 1.24 helper.make_model (opset 18) and checked with
# checker.check_model(..., full_check=True). Keeping only the wire fixtures makes
# the frontend test independent of ONNX, protobuf and NumPy at runtime.
# Conv(x0[1,4,9,9], x1[8,2,3,3], dilations=2, group=2, pads=1, strides=2)
# -> unannotated intermediate -> Relu -> y[1,8,4,4].
_CONV: bytes = bytes.fromhex(
    "080e120970726f6f666c696e653ac7010a580a0278300a0278311201762204436f6e762a120a0964696c6174696f"
    "6e7340024002a001072a0c0a0567726f75701802a001022a110a04706164734001400140014001a001072a100a"
    "077374726964657340024002a001070a0c0a0176120179220452656c751204436f6e765a1c0a02783012160a14"
    "080112100a0208010a0208040a0208090a0208095a1c0a02783112160a14080112100a0208080a0208020a0208"
    "030a020803621b0a017912160a14080112100a0208010a0208080a0208040a02080442040a001012"
)
# MatMul(x0[2,1,3,4], x1[5,4,6]) -> Relu -> y[2,5,3,6].
_MATMUL: bytes = bytes.fromhex(
    "080e120970726f6f666c696e653a80010a130a0278300a02783112017622064d61744d756c0a0c0a0176120179"
    "220452656c7512064d61744d756c5a1c0a02783012160a14080112100a0208020a0208010a0208030a0208045a"
    "180a02783112120a100801120c0a0208050a0208040a020806621b0a017912160a14080112100a0208020a0208"
    "050a0208030a02080642040a001012"
)


def test_graph_shapes_and_new_cost_rule(tmp_path: Path) -> None:
    path: Path = tmp_path / "conv.onnx"
    path.write_bytes(_CONV)
    normal: dict[str, Any] = analyze_onnx_file(path, "h100", phase="fwd")
    node, relu = normal["dag"].nodes
    assert node.attrs == {"M": 16, "N": 8, "K": 18}
    assert node.W_fwd == 2 * 16 * 8 * 18
    assert relu.parents == (0,) and relu.W_fwd == 128
    assert not normal["auto_inferred_ops"]

    # Rename to a vendor op of identical wire length. Unknowns use an explicitly
    # marked default estimate until the user supplies a formula for the op.
    path.write_bytes(_CONV.replace(b"Relu", b"Ramp"))
    assumed: dict[str, Any] = analyze_onnx_file(path, "h100")
    assert assumed["auto_inferred_ops"] == {"Ramp": "onnx.default"}
    rule: dict[str, Any] = {"extends": "Relu", "work": "elements * 3", "dx_ratio": 2}
    with use_config({"catalogs": {"onnx": {"Ramp": rule}}}):
        custom: dict[str, Any] = analyze_onnx_file(path, "h100")
        assert custom["auto_inferred_ops"] == {}
        assert custom["dag"].nodes[1].W_fwd == 384
        assert custom["dag"].nodes[1].W_bwd_dx == 768


def test_matmul_broadcast_and_invalid_input_name(tmp_path: Path) -> None:
    path: Path = tmp_path / "mm.onnx"
    path.write_bytes(_MATMUL)
    report: dict[str, Any] = analyze_onnx_file(path, "h100")
    node: Any = report["dag"].nodes[0]
    assert node.attrs == {"M": 30, "N": 6, "K": 4}
    assert node.W_fwd == 2 * 2 * 5 * 3 * 4 * 6
    with use_config({"catalogs": {"onnx": {"MatMul": {"work": "M * unknown"}}}}):
        with pytest.raises(ConfigError, match="onnx.MatMul.*unknown"):
            analyze_onnx_file(path, "h100")
