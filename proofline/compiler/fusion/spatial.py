"""Translate framework metadata into one reusable native spatial workload."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict, cast

from proofline._native import spatial as native
from proofline.compiler.fusion.policy import (
    SpatialSearch,
    register_risk,
    spatial_search,
)
from proofline.compiler.fusion.roles import _is_pure_deterministic_op
from proofline.graph.autodiff_bounds import OpNode
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU
from proofline.scheduling.gemm_domain import machine
from proofline.scheduling.policies import SpatialPolicy, resolve_policy
from proofline.scheduling.spatial import describe_tiles

Plane = tuple[int, int]
Shape = tuple[int, ...]
ExtentMap = dict[int, int]


@dataclass(frozen=True, slots=True)
class SpatialFacts:
    id: int
    parents: tuple[int, ...]
    role: str
    radius: int
    signature: int
    output: Shape
    inputs: tuple[Shape, ...]
    kernel: Plane
    stride: Plane
    dilation: Plane
    output_cap: Plane
    sample_input: Shape
    sample_output: Shape
    support: int
    work: float
    gradient_work: float


def _facts(
    nodes: list[OpNode], roles: dict[int, tuple[str, int]]
) -> list[SpatialFacts]:
    """Retain geometry and intern signatures only within this model snapshot."""
    signatures: dict[tuple[Any, ...], int] = {}
    result: list[SpatialFacts] = []
    for node in nodes:
        attrs: dict[str, Any] = node.attrs
        role, radius = roles[node.id]
        signature: int = 0
        if role == "spatial_stencil" and attrs.get("param_root_ids"):
            # JSON-loaded graphs use lists for the same tuple-valued metadata.
            key: tuple[Any, ...] = (
                node.name,
                *(
                    tuple(attrs[name])
                    if isinstance(attrs.get(name), list)
                    else attrs.get(name)
                    for name in (
                        "param_root_ids",
                        "c_in",
                        "c_out",
                        "kh",
                        "kw",
                        "stride",
                        "dilation",
                    )
                ),
            )
            signature = signatures.setdefault(key, len(signatures) + 1)
        output: Shape = attrs.get("out_shape") or ()
        inputs: tuple[Shape, ...] = attrs.get("in_shapes") or ()
        sample_input: Shape = ()
        sample_output: Shape = ()
        support: int = 0
        if role == "resample_up":
            mode: str = str(attrs.get("upsample_mode", "bilinear"))
            support = 0 if "nearest" in mode else 2 if "bicubic" in mode else 1
            sample_input = attrs.get("upsample_in_spatial") or (
                inputs[0][2:] if inputs else ()
            )
            sample_output = attrs.get("upsample_out_spatial") or output[2:]
        result.append(
            SpatialFacts(
                node.id,
                node.parents,
                role,
                radius,
                signature,
                output,
                inputs,
                (int(attrs.get("kh") or 3), int(attrs.get("kw") or 3)),
                (
                    max(1, int(attrs.get("stride_h") or 1)),
                    max(1, int(attrs.get("stride_w") or 1)),
                ),
                (
                    max(1, int(attrs.get("dilation_h") or 1)),
                    max(1, int(attrs.get("dilation_w") or 1)),
                ),
                (int(attrs.get("h_out") or 0), int(attrs.get("w_out") or 0)),
                sample_input,
                sample_output,
                support,
                node.W_fwd,
                node.W_bwd_dx,
            )
        )
    return result


def spatial_model(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    max_regs_per_thread: int,
) -> native.SpatialModel:
    policy: SpatialSearch = spatial_search()
    cap: ArchCapability = get_arch_capability(device)
    return native.SpatialModel(
        _facts(group_nodes, roles),
        machine(device),
        resolve_policy("spatial", SpatialPolicy),
        policy,
        b_elem,
        max_regs_per_thread,
        policy.threads(cap.warp_size, cap.max_threads_per_cta),
    )


def _axes(nodes: list[OpNode], planes: list[list[int]]) -> tuple[ExtentMap, ExtentMap]:
    mapping: dict[int, list[int]] = dict(
        sorted((n.id, p) for n, p in zip(nodes, planes, strict=True))
    )
    return {i: p[0] for i, p in mapping.items()}, {i: p[1] for i, p in mapping.items()}


def _dag_spatial_tile_extent(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    out_h: int,
    out_w: int,
) -> tuple[int, int, int, float, ExtentMap, ExtentMap, ExtentMap, ExtentMap]:
    h, w, radius, ratio, needs, strides = native.extent(
        _facts(group_nodes, roles), (out_h, out_w), False
    )
    return h, w, radius, ratio, *_axes(group_nodes, needs), *_axes(group_nodes, strides)


def _dag_spatial_tile_extent_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    dx_tile_h: int,
    dx_tile_w: int,
) -> tuple[int, int, int, float, ExtentMap, ExtentMap]:
    h, w, radius, ratio, needs, _ = native.extent(
        _facts(group_nodes, roles), (dx_tile_h, dx_tile_w), True
    )
    return h, w, radius, ratio, *_axes(group_nodes, needs)


def _solve_2d_sram_tile(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    max_regs_per_thread: int,
    *,
    model: native.SpatialModel | None = None,
) -> dict[str, Any]:
    if model is None:
        model = spatial_model(group_nodes, roles, device, b_elem, max_regs_per_thread)
    tile, shapes, (points, failures) = model.forward([n.id for n in group_nodes])
    tile["register_spill_risk"] = register_risk(
        tile["est_regs_per_thread"], max_regs_per_thread, spatial_search()
    )
    tile["alternative_tiles"], tile["rejected_tiles"] = describe_tiles(
        points,
        failures,
        shapes,
        device,
        max_regs_per_thread,
        resolve_policy("spatial", SpatialPolicy),
    )
    return tile


def _find_on_the_fly_recompute(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
) -> list[str]:
    """Identify pure, deterministic lightweight pointwise/norm ops inside a fused kernel worth recomputing vs HBM spill."""
    bw = max(1e9, float(device.BW))
    f_alu = max(1e9, float(device.peak_flops("fp32")))
    out: list[str] = []
    for n in group_nodes:
        if not _is_pure_deterministic_op(n):
            continue
        role, _r = roles[n.id]
        if role not in ("pointwise", "norm"):
            continue
        ob = float(n.attrs.get("out_bytes", 0.0))
        if ob < 64e3:
            continue
        t_remat = float(n.W_fwd) / f_alu
        t_hbm_rw = (2.0 * ob) / bw
        if t_remat < t_hbm_rw * 0.65:
            out.append(f"{n.name}#{n.id}")
    return out[:6]


class _DepthExtent(TypedDict, total=False):
    tile_d: int
    req_in_d: int


class BackwardTile(_DepthExtent):
    """Spatial and pointwise dX contracts share these cost and geometry fields."""

    has_spatial_2d: bool
    tile_h: int
    tile_w: int
    tile_c: int
    req_in_h: int
    req_in_w: int
    halo_radius: int
    rolled_loop_steps: int
    halo_compute_overhead_pct: float
    w_bwd_dx_eff: float
    est_smem_kb: float
    est_regs_per_thread: int
    est_occupancy_pct: float
    register_spill_risk: str
    infeasible: bool


def _solve_2d_sram_tile_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    fwd_tile_info: dict[str, Any],
    *,
    max_regs_per_thread: int,
    model: native.SpatialModel | None = None,
) -> BackwardTile:
    """Independent 2D/3D SRAM halo backward solver tiling over the `dX` spatial grid with exact transposed-halo extents."""
    if model is None:
        model = spatial_model(group_nodes, roles, device, b_elem, max_regs_per_thread)
    policy: SpatialSearch = spatial_search()
    registers: int = policy.backward_registers(
        int(fwd_tile_info.get("est_regs_per_thread", 32))
    )
    tile: dict[str, Any] = model.backward(
        [n.id for n in group_nodes],
        bool(fwd_tile_info.get("has_spatial_2d", False)),
        int(fwd_tile_info.get("halo_radius", 0)),
        registers,
    )
    tile["rolled_loop_steps"] = int(fwd_tile_info.get("rolled_loop_steps", 1))
    tile["register_spill_risk"] = register_risk(registers, max_regs_per_thread, policy)
    return cast(BackwardTile, tile)
