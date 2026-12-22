"""Translate trace metadata and scoped resources once for both FlashAttention passes."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

from proofline._native.attention_forward import Target
from proofline.compiler.fusion.contracts import _fmt_shape
from proofline.compiler.fusion.policy import (
    AttentionPolicy,
    AttentionSearch,
    attention_search,
)
from proofline.config import current_config
from proofline.graph.operator_policy import attention_accounting
from proofline.hardware.arch_specs import (
    ArchCapability,
    get_arch_capability,
    native_architecture,
)
from proofline.hardware.devices import GPU, _dtype_key


class FlashTarget(NamedTuple):
    native: Target
    capability: ArchCapability
    policy: AttentionPolicy


def _targets() -> Callable[[GPU, str], FlashTarget]:
    @lru_cache(maxsize=128)
    def resolve(device: GPU, dtype: str) -> FlashTarget:
        cap: ArchCapability = get_arch_capability(device)
        search: AttentionSearch = attention_search(
            cap.warp_size, cap.max_threads_per_cta
        )
        target: Target = Target(
            device.resource_profile(),
            native_architecture(device),
            _dtype_key(dtype),
            search.policy,
            search.forward,
            search.backward,
            attention_accounting(),
        )
        return FlashTarget(target, cap, search.policy)

    return resolve


def flash_target(device: GPU, dtype: str) -> FlashTarget:
    """A configuration snapshot owns its immutable device × precision plans."""
    resolve: Callable[[GPU, str], FlashTarget] = current_config().memoize(_targets)
    return resolve(device, dtype)


class Extents(NamedTuple):
    batch: int
    heads: int
    h_q: int
    h_k: int
    h_v: int
    n_q: int
    n_kv: int
    d_qk: int
    d_v: int
    k_heads_total: int
    v_heads_total: int


class Storage(NamedTuple):
    element: float
    query: float
    key: float
    value: float
    output: float
    mask: float


class Modifiers(NamedTuple):
    packed: bool
    bias: bool
    mask: bool
    floating_mask: bool
    softcap: bool
    dropout: bool
    causal: bool
    bottom_right: bool
    native_sdpa: bool


class FlashInputs(NamedTuple):
    extents: Extents
    storage: Storage
    modifiers: Modifiers
    window: tuple[int, int]


class AttentionTrace(NamedTuple):
    inputs: FlashInputs
    labels: tuple[str, str, str, str]
    h_kv: int
    layout: str
    alignment: str
    dropout: float


def attention_trace(
    attn: dict[str, Any], width: float, *, backward: bool
) -> AttentionTrace:
    b: int = max(0, int(attn.get("batch", 1)))
    heads: int = max(0, int(attn.get("b_heads", 0)))
    hq: int = max(0, int(attn.get("h_q", 0)))
    hkv: int = max(0, int(attn.get("h_kv", hq)))
    hk: int = max(0, int(attn.get("h_k", hkv)))
    hv: int = max(0, int(attn.get("h_v", hkv)))
    # Legacy backward records had one broadcast KV extent. New traces supply
    # both physical head totals explicitly, including asymmetric GQA.
    kv: int = max(0, int(attn.get("kv_heads_total", b * hkv if hkv else heads)))
    keys: int = max(
        0, int(attn.get("k_heads_total", kv if backward or not hk else b * hk))
    )
    values: int = max(
        0, int(attn.get("v_heads_total", kv if backward or not hv else b * hv))
    )
    nq: int = max(0, int(attn.get("n_q", 0)))
    nkv: int = max(0, int(attn.get("n_kv", 0)))
    qk: int = max(0, int(attn.get("d_qk", 0)))
    dv: int = max(0, int(attn.get("d_v", 0)))
    extents: Extents = Extents(b, heads, hq, hk, hv, nq, nkv, qk, dv, keys, values)
    q: Any = attn.get("q_shape")
    k: Any = attn.get("k_shape")
    v: Any = attn.get("v_shape")
    o: Any = attn.get("out_shape")
    storage: Storage = Storage(
        width,
        float(math.prod(map(int, q)) if q else heads * nq * qk) * width,
        float(math.prod(map(int, k)) if k else keys * nkv * qk) * width,
        float(math.prod(map(int, v)) if v else values * nkv * dv) * width,
        float(math.prod(map(int, o)) if o else heads * nq * dv) * width,
        float(attn.get("attn_mask_bytes", 0.0)),
    )
    labels: tuple[str, str, str, str] = (
        _fmt_shape(q or (b, hq, nq, qk)),
        _fmt_shape(k or (b, hk, nkv, qk)),
        _fmt_shape(v or (b, hv, nkv, dv)),
        _fmt_shape(o or (b, hq, nq, dv)),
    )
    layout: str = str(attn.get("layout", "bhsd"))
    alignment: str = str(attn.get("causal_alignment", "top_left"))
    bias: bool = bool(attn.get("has_bias"))
    dropout: float = float(attn.get("dropout_p", 0.0))
    modifiers: Modifiers = Modifiers(
        layout == "qkvpacked",
        bias,
        bool(attn.get("has_attn_mask")),
        bool(attn.get("attn_mask_is_float", bias))
        and not attn.get("attn_mask_is_bool"),
        bool(attn.get("has_softcap") or attn.get("softcap") is not None),
        dropout > 0.0,
        bool(attn.get("is_causal")),
        alignment == "bottom_right",
        attn.get("source") == "native_sdpa",
    )
    ws: Any = attn.get("window_size")
    window: tuple[int, int] = (
        (int(ws[0]), int(ws[1]))
        if isinstance(ws, (tuple, list)) and len(ws) == 2
        else (-1, -1)
    )
    return AttentionTrace(
        FlashInputs(extents, storage, modifiers, window),
        labels,
        hkv,
        layout,
        alignment,
        dropout,
    )
