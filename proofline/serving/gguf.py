"""GGUF front end: lower packed tensor payloads to the native inference trajectory."""

from __future__ import annotations

import os
import pathlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofline._native import hardware, inference
from proofline._utils import strict_int
from proofline.config import Catalog, current_config, settings
from proofline.hardware.devices import GPU
from proofline.serving.generation import (
    ServingPolicy,
    default_device,
    prefill_metrics,
    selected,
    serving_policy,
)


@dataclass(frozen=True)
class Block:
    elements: int
    bytes: int
    id: int | None = None
    aliases: tuple[str, ...] = ()
    nonlinear: bool = False


def _layout(name: str, row: Mapping[str, Any]) -> Block:
    layout: Block = Block(**row)
    strict_int(layout.elements, "elements", min_val=1)
    strict_int(layout.bytes, "bytes", min_val=1)
    if layout.id is not None:
        strict_int(layout.id, "id", min_val=0)
    if not isinstance(layout.nonlinear, bool):
        raise TypeError(f"{name}.nonlinear must be boolean")
    if not isinstance(layout.aliases, tuple) or not all(
        isinstance(s, str) and s for s in layout.aliases
    ):
        raise ValueError(f"{name}.aliases must contain nonempty strings")
    return layout


GGML: Catalog[Block] = Catalog("ggml", _layout)


@dataclass(frozen=True)
class GGUFDefaults:
    architecture: str
    layers: int
    width: int
    ffn_expansion: int
    heads: int
    context: int
    top_k: int
    vocabulary: int
    fallback_layout: str
    draft_architectures: tuple[str, ...]
    dense_markers: tuple[str, ...]
    expert_markers: tuple[str, ...]
    external_markers: tuple[str, ...]


def _defaults(name: str, row: Mapping[str, Any]) -> GGUFDefaults:
    defaults: GGUFDefaults = GGUFDefaults(**row)
    for key in (
        "layers",
        "width",
        "ffn_expansion",
        "heads",
        "context",
        "top_k",
        "vocabulary",
    ):
        strict_int(row[key], key, min_val=1)
    for key in (
        "draft_architectures",
        "dense_markers",
        "expert_markers",
        "external_markers",
    ):
        if not isinstance(row[key], tuple) or not all(
            isinstance(s, str) and s for s in row[key]
        ):
            raise ValueError(f"{name}.{key} must contain nonempty strings")
    if not isinstance(defaults.architecture, str) or not defaults.architecture:
        raise ValueError("architecture must be a nonempty string")
    if defaults.fallback_layout not in GGML:
        raise ValueError(f"unknown fallback layout: {defaults.fallback_layout!r}")
    return defaults


GGUF: Catalog[GGUFDefaults] = Catalog("gguf", _defaults)


def _block_tables() -> tuple[dict[int, Block], dict[str, float]]:
    ids: dict[int, Block] = {}
    bpe: dict[str, float] = {}
    for key, block in GGML.items():
        if block.id is not None:
            if block.id in ids:
                raise ValueError(f"duplicate GGML type id {block.id}")
            ids[block.id] = block
        for alias in (key, *block.aliases):
            if alias.lower() in bpe:
                raise ValueError(f"ambiguous GGML format {alias!r}")
            bpe[alias.lower()] = block.bytes / block.elements
    return ids, bpe


def validate_catalogs() -> None:
    current_config().memoize(_block_tables)
    selected(GGUF, "gguf")
    _ggml_kv_bytes_per_elem(settings("serving")["gguf_kv_dtype"])


def _ggml_tensor_payload_bytes(dims: Sequence[int], ggml_type_id: int) -> int:
    if not dims:
        return 0
    block: Block | None = (
        current_config().memoize(_block_tables)[0].get(int(ggml_type_id))
    )
    if block is None:
        block = GGML[selected(GGUF, "gguf").fallback_layout]
    rows: int = 1
    for s in dims[1:]:
        rows *= max(1, int(s))
    return (
        (max(1, int(dims[0])) + block.elements - 1)
        // block.elements
        * block.bytes
        * rows
    )


def _ggml_kv_bytes_per_elem(kv_dtype: str) -> float:
    bpe: dict[str, float] = current_config().memoize(_block_tables)[1]
    key: str = str(kv_dtype).lower().strip()
    if key not in bpe:
        raise ValueError(
            f"Unknown GGML KV-cache dtype {kv_dtype!r}; supported={sorted(bpe)}"
        )
    return bpe[key]


def _is_routed_expert_tensor(
    name: str, dims: Sequence[int], policy: GGUFDefaults
) -> bool:
    low: str = name.lower()
    if any(sh in low for sh in policy.dense_markers):
        return False
    if any(ex in low for ex in policy.expert_markers):
        return True
    return len(dims) >= 3 and low.startswith("blk.") and ".ffn_" in low


def _is_ngram_or_external_table(name: str, policy: GGUFDefaults) -> bool:
    low: str = name.lower()
    return any(tok in low for tok in policy.external_markers)


def scan_gguf_file(
    gguf_path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], dict[str, Any]]:
    """Validated v2/v3 little/big-endian GGUF header scanner returning `(meta, tensor_map, file_stats)`.

    `tensor_map` maps `tensor_name -> (dims, ggml_type_id, exact_payload_bytes)` derived strictly
    from GGML block geometry (never inflating tensor traffic with 32-byte alignment padding).
    """
    p: pathlib.Path = pathlib.Path(gguf_path)
    file_sz: int = p.stat().st_size
    if file_sz < 24:
        raise ValueError(f"Truncated GGUF header (<24 bytes): {gguf_path}")

    with p.open("rb") as fh:
        magic: bytes = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")
        raw_ver: bytes = fh.read(4)
        ver_le: int = struct.unpack("<I", raw_ver)[0]
        ver_be: int = struct.unpack(">I", raw_ver)[0]
        if ver_le in (2, 3):
            end_ch, ver = "<", ver_le
        elif ver_be in (2, 3):
            end_ch, ver = ">", ver_be
        else:
            raise ValueError(
                f"Unsupported GGUF version (le={ver_le}, be={ver_be}): {gguf_path}"
            )

        n_tensors, n_kv = struct.unpack(f"{end_ch}QQ", fh.read(16))
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise ValueError(
                f"Corrupt GGUF header counts (n_tensors={n_tensors}, n_kv={n_kv}): {gguf_path}"
            )

        def _read_exact(nb: int) -> bytes:
            if nb < 0 or fh.tell() + nb > file_sz:
                raise ValueError(
                    f"Unexpected EOF reading {nb} bytes in GGUF header: {gguf_path}"
                )
            buf: bytes = fh.read(nb)
            if len(buf) != nb:
                raise ValueError(f"Short read in GGUF header: {gguf_path}")
            return buf

        def _r_str() -> str:
            ln: int = struct.unpack(f"{end_ch}Q", _read_exact(8))[0]
            if ln > 64 * 1024 * 1024:
                raise ValueError(f"Implausible GGUF string length {ln}: {gguf_path}")
            return _read_exact(int(ln)).decode("utf-8", errors="replace")

        scalar_fmt: dict[int, str] = {
            0: f"{end_ch}B",
            1: f"{end_ch}b",
            2: f"{end_ch}H",
            3: f"{end_ch}h",
            4: f"{end_ch}I",
            5: f"{end_ch}i",
            6: f"{end_ch}f",
            7: "?",
            10: f"{end_ch}Q",
            11: f"{end_ch}q",
            12: f"{end_ch}d",
        }

        def _r_val(vt: int, skip_large_arrays: bool = True, depth: int = 0) -> Any:
            if depth > 8:
                raise ValueError(f"GGUF array nesting depth exceeded (>8): {gguf_path}")
            if vt in scalar_fmt:
                fmt: str = scalar_fmt[vt]
                return struct.unpack(fmt, _read_exact(struct.calcsize(fmt)))[0]
            if vt == 8:
                return _r_str()
            if vt == 9:
                at, alen = struct.unpack(f"{end_ch}IQ", _read_exact(12))
                if skip_large_arrays and alen > 64:
                    if at in scalar_fmt:
                        skip_b: int = struct.calcsize(scalar_fmt[at]) * int(alen)
                        if fh.tell() + skip_b > file_sz:
                            raise ValueError(
                                f"GGUF array skip exceeds file size: {gguf_path}"
                            )
                        fh.seek(skip_b, 1)
                    else:
                        for _ in range(int(alen)):
                            _r_val(at, skip_large_arrays=True, depth=depth + 1)
                    return {"_array_len": int(alen)}
                return [
                    _r_val(at, skip_large_arrays=skip_large_arrays, depth=depth + 1)
                    for _ in range(int(alen))
                ]
            raise ValueError(f"Unsupported GGUF metadata value type: {vt}")

        meta: dict[str, Any] = {}
        for _ in range(int(n_kv)):
            key: str = _r_str()
            vtype: int = struct.unpack(f"{end_ch}I", _read_exact(4))[0]
            meta[key] = _r_val(vtype)

        entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(int(n_tensors)):
            tname: str = _r_str()
            nd: int = struct.unpack(f"{end_ch}I", _read_exact(4))[0]
            if nd > 8:
                raise ValueError(f"Invalid GGUF tensor rank {nd} for {tname!r}")
            dims: tuple[int, ...] = tuple(
                int(struct.unpack(f"{end_ch}Q", _read_exact(8))[0])
                for _ in range(int(nd))
            )
            ttype, offset = struct.unpack(f"{end_ch}IQ", _read_exact(12))
            entries.append((tname, dims, int(ttype), int(offset)))

        align: int = max(1, int(meta.get("general.alignment", 32) or 32))
        pos: int = fh.tell()
        data_base: int = ((pos + align - 1) // align) * align

    entries_sorted: list[tuple[str, tuple[int, ...], int, int]] = sorted(
        entries, key=lambda x: x[3]
    )
    tensor_bytes: dict[str, tuple[tuple[int, ...], int, int]] = {}
    max_data_end: int = 0
    for nm, dims, tt, off in entries_sorted:
        payload_b: int = _ggml_tensor_payload_bytes(dims, tt)
        max_data_end = max(max_data_end, off + payload_b)
        tensor_bytes[nm] = (dims, tt, payload_b)

    fstats: dict[str, Any] = {
        "version": int(ver),
        "endian": "little" if end_ch == "<" else "big",
        "file_bytes": int(file_sz),
        "n_tensors": int(n_tensors),
        "data_base": int(data_base),
        "data_truncated_mock": bool(file_sz < data_base + max_data_end),
    }
    return meta, tensor_bytes, fstats


def inspect_gguf_header(gguf_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a `.gguf` v2/v3 metadata & tensor header in pure Python (`0 MB` weight load).

    Separates:
      - `always_active_dense` backbone weights (including tied `token_embd.weight` when `output.weight` is shared),
      - `routed_expert` packed 3D / MoE expert pools (`n_routed_experts`, `n_active_routed_experts`),
      - `ngram_ple` external lookup tables (e.g. 51.2B N-gram in `Qwen3.8-Flash-Next`),
      - `mtp_nextn` speculative auxiliary blocks, and separate `d_head_k` / `d_head_v` + QSA sparse KV budget.
    """
    p: pathlib.Path = pathlib.Path(gguf_path)
    meta, tensor_bytes, fstats = scan_gguf_file(p)

    defaults: GGUFDefaults = selected(GGUF, "gguf")
    arch: str = str(meta.get("general.architecture", defaults.architecture))
    block_count: int = int(meta.get(f"{arch}.block_count", defaults.layers))
    nextn_layers: int = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    mtp_block_indices: set[int] = set()
    for nm in tensor_bytes:
        if ".nextn." in nm and nm.startswith("blk."):
            try:
                mtp_block_indices.add(int(nm.split(".")[1]))
            except ValueError:
                pass
    n_backbone: int = (
        block_count - len(mtp_block_indices)
        if mtp_block_indices
        else max(1, block_count - nextn_layers)
    )

    full_attn_interval: int = int(meta.get(f"{arch}.full_attention_interval", 1) or 1)
    if full_attn_interval > 1:
        n_full_attn: int = n_backbone // full_attn_interval
        n_ssm: int = n_backbone - n_full_attn
    else:
        n_full_attn = n_backbone
        n_ssm = 0

    d_model: int = int(meta.get(f"{arch}.embedding_length", defaults.width))
    d_ff: int = int(
        meta.get(f"{arch}.feed_forward_length", defaults.ffn_expansion * d_model)
    )
    n_q: int = int(meta.get(f"{arch}.attention.head_count", defaults.heads))
    n_kv_h: int = int(meta.get(f"{arch}.attention.head_count_kv", n_q))
    d_head_k: int = int(
        meta.get(f"{arch}.attention.key_length", d_model // max(1, n_q))
    )
    d_head_v: int = int(meta.get(f"{arch}.attention.value_length", d_head_k))
    ctx_len: int = int(meta.get(f"{arch}.context_length", defaults.context))
    sparse_kv_budget: int = int(
        meta.get(
            f"{arch}.attention.sparse_kv_budget",
            meta.get(f"{arch}.qsa.block_budget_tokens", 0),
        )
        or 0
    )

    n_routed_exps: int = int(meta.get(f"{arch}.expert_count", 0) or 0)
    if n_routed_exps == 0:
        for nm, (dims, _, _) in tensor_bytes.items():
            if _is_routed_expert_tensor(nm, dims, defaults) and len(dims) >= 3:
                n_routed_exps = max(n_routed_exps, int(dims[2]))
    n_used_exps: int = int(
        meta.get(
            f"{arch}.expert_used_count",
            (min(defaults.top_k, n_routed_exps) if n_routed_exps > 0 else 0),
        )
        or 0
    )

    tok_arr: Any = meta.get("tokenizer.ggml.tokens")
    vocab_size: int = (
        int(tok_arr["_array_len"])
        if isinstance(tok_arr, dict) and "_array_len" in tok_arr
        else (len(tok_arr) if isinstance(tok_arr, list) else defaults.vocabulary)
    )
    if "output.weight" in tensor_bytes and len(tensor_bytes["output.weight"][0]) == 2:
        vocab_size = max(vocab_size, int(tensor_bytes["output.weight"][0][1]))
    elif (
        "token_embd.weight" in tensor_bytes
        and len(tensor_bytes["token_embd.weight"][0]) == 2
    ):
        vocab_size = max(vocab_size, int(tensor_bytes["token_embd.weight"][0][1]))

    ssm_state: int = int(meta.get(f"{arch}.ssm.state_size", 0) or 0)
    ssm_heads: int = int(meta.get(f"{arch}.ssm.time_step_rank", 0) or 0)
    ssm_inner: int = int(meta.get(f"{arch}.ssm.inner_size", 0) or 0)

    has_explicit_output: bool = "output.weight" in tensor_bytes
    tied_lm_head: bool = (not has_explicit_output) and (
        "token_embd.weight" in tensor_bytes
    )
    _emb_dims, _, emb_bytes = tensor_bytes.get("token_embd.weight", ((), 0, 0))
    mtp_bytes: int = 0
    sparse_selector_bytes: int = 0
    ngram_ple_bytes: int = 0

    always_active_bytes: int = 0
    always_active_params: int = 0
    routed_pool_bytes: int = 0
    routed_pool_params: int = 0
    total_params: int = 0
    total_payload_bytes: int = 0

    for nm, (dims, _, b_sz) in tensor_bytes.items():
        numel: int = 1
        for s in dims:
            numel *= int(s)
        total_params += numel
        total_payload_bytes += b_sz
        if nm.startswith(("selector_predecessor", "selector_successor")):
            sparse_selector_bytes += b_sz
            continue
        if _is_ngram_or_external_table(nm, defaults):
            ngram_ple_bytes += b_sz
            continue
        if mtp_block_indices and nm.startswith("blk."):
            index: str = nm.split(".", 2)[1]
            if index.isdecimal() and int(index) in mtp_block_indices:
                mtp_bytes += b_sz
                continue
        if nm == "token_embd.weight":
            if tied_lm_head:
                always_active_bytes += b_sz
                if len(dims) >= 2:
                    always_active_params += numel
            continue
        if n_routed_exps > 0 and _is_routed_expert_tensor(nm, dims, defaults):
            routed_pool_bytes += b_sz
            routed_pool_params += numel
        else:
            always_active_bytes += b_sz
            if len(dims) >= 2:
                always_active_params += numel

    exp_frac_1tok: float = (
        (float(n_used_exps) / float(n_routed_exps)) if n_routed_exps > 0 else 0.0
    )
    active_params_1tok: int = round(
        always_active_params + routed_pool_params * exp_frac_1tok
    )
    active_bytes_1tok: int = round(
        always_active_bytes + routed_pool_bytes * exp_frac_1tok
    )

    return {
        "path": str(p),
        "name": str(meta.get("general.name", p.stem)),
        "architecture": arch,
        "gguf_version": fstats["version"],
        "endian": fstats["endian"],
        "file_bytes": fstats["file_bytes"],
        "total_tensor_payload_bytes": int(total_payload_bytes),
        "data_truncated_mock": fstats["data_truncated_mock"],
        "n_tensors": fstats["n_tensors"],
        "n_backbone_layers": int(n_backbone),
        "n_mtp_layers": len(mtp_block_indices) or nextn_layers,
        "n_full_attn_layers": int(n_full_attn),
        "n_ssm_layers": int(n_ssm),
        "full_attention_interval": int(full_attn_interval),
        "d_model": d_model,
        "d_ff": d_ff,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv_h,
        "d_head": d_head_k,
        "d_head_k": d_head_k,
        "d_head_v": d_head_v,
        "sparse_attn_kv_budget": sparse_kv_budget,
        "n_routed_experts": n_routed_exps,
        "n_active_routed_experts": n_used_exps,
        "tied_lm_head": tied_lm_head,
        "vocab_size": vocab_size,
        "context_length": ctx_len,
        "ssm_state_size": ssm_state,
        "ssm_heads": ssm_heads,
        "ssm_inner_size": ssm_inner,
        "is_block_diffusion_draft": arch in defaults.draft_architectures
        or not bool(meta.get(f"{arch}.attention.causal", True)),
        "total_params": int(total_params),
        "always_active_params": int(always_active_params),
        "always_active_weight_bytes": int(always_active_bytes),
        "routed_expert_pool_params": int(routed_pool_params),
        "routed_expert_pool_bytes": int(routed_pool_bytes),
        "active_dense_params": active_params_1tok,
        "active_dense_weight_bytes": active_bytes_1tok,
        "token_embd_bytes": int(emb_bytes),
        "ngram_ple_bytes": int(ngram_ple_bytes),
        "mtp_nextn_bytes": int(mtp_bytes),
        "sparse_selector_bytes": int(sparse_selector_bytes),
        "effective_bytes_per_active_param": float(active_bytes_1tok)
        / max(1.0, float(active_params_1tok)),
    }


def analyze_gguf_generation(
    gguf_path: str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    kv_dtype: str | None = None,
    context_capacity: int | None = None,
    batch_size: int | None = None,
    draft_gguf_path: str | os.PathLike[str] | None = None,
    spec_tokens: int = 0,
    expected_accept_tokens: float | None = None,
) -> dict[str, Any]:
    """Compute exact zero-RAM hardware Roofline lower bounds directly from `.gguf` model header(s).

    Supports dense, MoE, and hybrid SSM/Gated-DeltaNet + GQA models (e.g. `qwen35`), exact GGML
    `q4_0`/`q8_0`/`f16` KV-cache block sizing, allocated context VRAM overflow checks, and optional
    speculative decoding (`draft_gguf_path` + `spec_tokens`, both block-diffusion `dflash` and AR drafts).
    """
    convention: Mapping[str, Any] = settings("serving")
    prompt_len = convention["prompt_len"] if prompt_len is None else prompt_len
    gen_len = convention["gguf_gen_len"] if gen_len is None else gen_len
    kv_dtype = convention["gguf_kv_dtype"] if kv_dtype is None else kv_dtype
    batch_size = convention["batch_size"] if batch_size is None else batch_size
    device: GPU = gpu or default_device()
    info: dict[str, Any] = inspect_gguf_header(gguf_path)
    b_sz: int = max(1, int(batch_size))
    l0: int = max(1, int(prompt_len))
    t_gen: int = max(0, int(gen_len))
    draft_info: dict[str, Any] | None = (
        inspect_gguf_header(draft_gguf_path)
        if t_gen and draft_gguf_path is not None
        else None
    )
    b_kv: float = _ggml_kv_bytes_per_elem(kv_dtype)

    f_tc: float = float(device.peak_flops("bf16"))
    f_alu: float = float(device.peak_flops("fp32"))
    bw: float = float(device.BW)
    tau_g: float = float(device.tau_graph)

    n_full: int = int(info["n_full_attn_layers"])
    n_ssm: int = int(info["n_ssm_layers"])
    n_layers: int = int(info["n_backbone_layers"])
    hq: int = int(info["n_q_heads"])
    hkv: int = int(info["n_kv_heads"])
    dh_k: int = int(info["d_head_k"])
    dh_v: int = int(info["d_head_v"])
    dh_kv_sum: int = dh_k + dh_v
    qsa_budget: int = int(info.get("sparse_attn_kv_budget", 0) or 0)

    n_routed_e: int = int(info.get("n_routed_experts", 0) or 0)
    k_routed: int = int(info.get("n_active_routed_experts", 0) or 0)
    always_b: float = float(info["always_active_weight_bytes"])
    routed_pool_b: float = float(info["routed_expert_pool_bytes"])
    p_active: int = int(info["active_dense_params"])

    policy: ServingPolicy = serving_policy()
    ssm_width: int = int(info["ssm_inner_size"]) // max(1, int(info["ssm_heads"]))
    state_elements: int = (
        n_ssm * int(info["ssm_heads"]) * ssm_width * int(info["ssm_state_size"])
    )
    q_ssm_state_one_way: float = b_sz * state_elements * policy.ssm_state_bytes
    kv_unit_per_tok: float = n_full * b_sz * hkv * dh_kv_sum * b_kv
    k_spec: int = max(0, int(spec_tokens)) if t_gen else 0
    packed: inference.PackedModel = inference.PackedModel(
        always_b,
        routed_pool_b,
        k_routed / n_routed_e if n_routed_e else 0,
        p_active,
        n_full * hq * dh_kv_sum,
        state_elements,
        kv_unit_per_tok,
        2 * n_layers + 1,
        qsa_budget,
    )
    result: inference.PackedResult = inference.evaluate_packed(
        packed,
        inference.Machine(f_tc, f_alu, bw, tau_g),
        policy.coefficients(),
        l0,
        t_gen,
        b_sz,
        k_spec,
    )
    w_prefill_total: float = result.prefill_flops
    t_prefill_s: float = result.prefill_seconds
    tpot_nodraft_ms: float = result.decode_seconds * 1e3 / t_gen if t_gen else 0.0
    ceiling_nodraft_tok_s: float = (
        b_sz * t_gen / result.decode_seconds if result.decode_seconds > 0 else 0.0
    )

    spec_summary: dict[str, Any] | None = None
    if k_spec > 0:
        v_batch: int = 1 + k_spec
        t_target_verify_s: float = result.verify_seconds
        if draft_info is not None:
            is_bd: bool = bool(draft_info["is_block_diffusion_draft"])
            n_draft_passes: int = 1 if is_bd else k_spec
            q_draft: float = float(draft_info["active_dense_weight_bytes"]) * float(
                n_draft_passes
            )
            w_draft: float = float(
                2 * b_sz * k_spec * int(draft_info["active_dense_params"])
            )
            draft_stages: int = (
                2 * int(draft_info["n_backbone_layers"]) * n_draft_passes
            )
        else:
            q_draft = float(info["mtp_nextn_bytes"]) * float(k_spec)
            w_draft = float(2 * b_sz * k_spec * (p_active // max(1, n_layers)))
            draft_stages = 2 * k_spec
        t_draft_s: float = hardware.score(
            w_draft, q_draft, draft_stages, f_tc, bw, tau_g
        )
        t_cycle_s: float = t_target_verify_s + t_draft_s
        exp_acc: float = (
            float(expected_accept_tokens)
            if expected_accept_tokens is not None
            else (1.0 + policy.spec_accept_ratio * float(k_spec))
        )
        exp_acc = max(1.0, min(float(v_batch), exp_acc))
        spec_summary = {
            "spec_tokens": k_spec,
            "draft_name": draft_info["name"] if draft_info else "builtin_mtp",
            "is_block_diffusion_draft": bool(draft_info["is_block_diffusion_draft"])
            if draft_info
            else False,
            "has_empirical_acceptance": expected_accept_tokens is not None,
            "cycle_floor_ms": t_cycle_s * 1e3,
            "target_verify_floor_ms": t_target_verify_s * 1e3,
            "draft_propose_floor_ms": t_draft_s * 1e3,
            "full_accept_ceiling_tok_per_s": float(v_batch * b_sz)
            / max(t_cycle_s, 1e-12),
            "expected_accept_tokens": exp_acc,
            "expected_roofline_tok_per_s": float(exp_acc * b_sz)
            / max(t_cycle_s, 1e-12),
        }

    # 4. VRAM Footprint at allocated `context_capacity` (or `l0 + t_gen`)
    alloc_ctx: int = (
        int(context_capacity) if context_capacity is not None else (l0 + t_gen)
    )
    gib: float = float(1024**3)
    # Host-offloadable N-gram lookup tables do not require GPU VRAM
    gpu_resident_weight_bytes: int = int(info["total_tensor_payload_bytes"]) - int(
        info.get("ngram_ple_bytes", 0)
    )
    vram_main_gib: float = float(max(0, gpu_resident_weight_bytes)) / gib
    host_ngram_gib: float = float(info.get("ngram_ple_bytes", 0)) / gib
    vram_draft_gib: float = (
        float(
            max(
                0,
                int(draft_info["total_tensor_payload_bytes"])
                - int(draft_info.get("ngram_ple_bytes", 0)),
            )
        )
        / gib
        if draft_info
        else 0.0
    )
    vram_kv_alloc_gib: float = (kv_unit_per_tok * float(alloc_ctx)) / gib
    draft_ssm_bytes: float = 0.0
    if draft_info is not None:
        d_win: int = min(alloc_ctx, int(draft_info["context_length"]))
        d_dh_kv: int = int(draft_info["d_head_k"]) + int(draft_info["d_head_v"])
        d_kv_unit: float = (
            float(
                int(draft_info["n_full_attn_layers"])
                * b_sz
                * int(draft_info["n_kv_heads"])
                * d_dh_kv
            )
            * b_kv
        )
        vram_draft_kv_gib: float = (d_kv_unit * float(d_win)) / gib
        if int(draft_info["n_ssm_layers"]) > 0 and int(draft_info["ssm_heads"]) > 0:
            d_ssm_dv: int = int(draft_info["ssm_inner_size"]) // max(
                1, int(draft_info["ssm_heads"])
            )
            draft_ssm_bytes = float(
                b_sz
                * int(draft_info["n_ssm_layers"])
                * int(draft_info["ssm_heads"])
                * d_ssm_dv
                * int(draft_info["ssm_state_size"])
                * policy.ssm_state_bytes
            )
    else:
        vram_draft_kv_gib = 0.0
    vram_ssm_gib: float = (q_ssm_state_one_way + draft_ssm_bytes) / gib
    vram_total_gib: float = (
        vram_main_gib
        + vram_draft_gib
        + vram_kv_alloc_gib
        + vram_draft_kv_gib
        + vram_ssm_gib
    )
    dev_vram_gib: float = device.usable_vram_bytes() / gib

    return {
        "model_info": info,
        "draft_info": draft_info,
        "device": device.name,
        "kv_dtype": kv_dtype,
        "kv_bytes_per_elem": b_kv,
        "prompt_len": l0,
        "gen_len": t_gen,
        **prefill_metrics(t_gen, b_sz * l0, t_prefill_s),
        "allocated_context": alloc_ctx,
        "W_prefill_TFLOP": w_prefill_total / 1e12,
        "TTFT_floor_s": t_prefill_s,
        "TPOT_no_draft_floor_ms": tpot_nodraft_ms,
        "no_draft_ceiling_tok_per_s": ceiling_nodraft_tok_s,
        "speculative": spec_summary,
        "vram_main_weights_GiB": vram_main_gib,
        "host_ngram_offload_GiB": host_ngram_gib,
        "vram_draft_weights_GiB": vram_draft_gib,
        "vram_kv_allocated_GiB": vram_kv_alloc_gib,
        "vram_draft_kv_GiB": vram_draft_kv_gib,
        "vram_ssm_state_GiB": vram_ssm_gib,
        "vram_total_model_kv_GiB": vram_total_gib,
        "device_vram_GiB": dev_vram_gib,
        "headroom_GiB": dev_vram_gib - vram_total_gib,
        "fits_vram_cleanly": (dev_vram_gib - vram_total_gib)
        >= policy.gguf_headroom_gib,
    }
