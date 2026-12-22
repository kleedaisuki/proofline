"""Interpret kernel decorator names and extract static autotuning candidates."""
from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any

_BLOCK_PARAM_NAMES = frozenset({"XBLOCK", "RBLOCK", "YBLOCK", "BLOCK_M", "BLOCK_N", "BLOCK_K"})
_LANE_INDEX_NAMES = frozenset({"xindex", "rindex", "xoffset", "roffset", "lane", "offs", "tid"})


def _ast_dotted_name(expr: ast.AST | None) -> str:
    parts: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return ""
    return ".".join(reversed(parts))


_ALLOWED_TRITON_KERNEL_DECORATORS = frozenset(
    {
        "jit",
        "autotune",
        "heuristics",
        "triton.jit",
        "triton.autotune",
        "triton.heuristics",
        "tl.jit",
        "tl.autotune",
        "tl.heuristics",
        "triton.runtime.jit.jit",
        "triton.runtime.autotuner.autotune",
        "triton.runtime.autotuner.heuristics",
    }
)
_ALLOWED_TRITON_HEURISTICS_PREFIXES = (
    "triton_heuristics.",
    "inductor_heuristics.",
    "torch._inductor.runtime.triton_heuristics.",
    "torch._inductor.triton_heuristics.",
)
_ALLOWED_TRITON_HEURISTICS_FUNCS = frozenset(
    {
        "pointwise",
        "reduction",
        "persistent_reduction",
        "cooperative_reduction",
        "template",
        "foreach",
        "grid",
        "user_autotune",
        "autotune",
        "heuristics",
        "split_scan",
    }
)


def _is_allowed_triton_decorator_name(dotted: str) -> bool:
    if not dotted:
        return False
    if dotted in _ALLOWED_TRITON_KERNEL_DECORATORS:
        return True
    for pref in _ALLOWED_TRITON_HEURISTICS_PREFIXES:
        if dotted.startswith(pref):
            suffix = dotted[len(pref) :]
            if suffix in _ALLOWED_TRITON_HEURISTICS_FUNCS:
                return True
    return False


def _is_triton_kernel_decorator(dec: ast.AST) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return _is_allowed_triton_decorator_name(_ast_dotted_name(target))


def _const_pos_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) and node.value > 0:
        return int(node.value)
    return None


_ALLOWED_TRITON_CONFIG_CTORS = frozenset(
    {
        "Config",
        "triton.Config",
        "triton.runtime.Config",
        "triton.runtime.autotuner.Config",
        "triton.autotuner.Config",
    }
)


def _extract_dict_meta_checked(node: ast.Dict) -> tuple[dict[str, int], bool]:
    """Extract statically certain positive-int config metadata in evaluation order; later `**unpack`/dynamic keys invalidate earlier values (kills R10 P1-16!)."""
    out: dict[str, int] = {}
    has_dynamic = False
    for k_node, v_node in zip(node.keys, node.values):
        if k_node is None or not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            # `**unpack` or dynamic key expression (e.g. `key_name: 256`) can overwrite ANY previously set constant key!
            out.clear()
            has_dynamic = True
            continue
        k_str = k_node.value
        if k_str in ("num_warps", "num_stages") or k_str in _BLOCK_PARAM_NAMES:
            iv = _const_pos_int(v_node)
            if iv is not None:
                out[k_str] = iv
            else:
                out.pop(k_str, None)
                has_dynamic = True
    return out, has_dynamic


def _extract_dict_meta(node: ast.Dict) -> dict[str, int]:
    out, _ = _extract_dict_meta_checked(node)
    return out


def _is_triton_config_decorator(dec_name: str) -> bool:
    """Allowlist genuine Triton / TorchInductor launch-config decorators with exact namespace & method checks."""
    return _is_allowed_triton_decorator_name(dec_name)


def _extract_decorator_configs(decorators: Sequence[ast.AST]) -> list[dict[str, Any]]:
    """Extract per-configuration launch tuples (`num_warps`, `num_stages`, block sizes) via AST without collapsing autotune lists."""
    configs: list[dict[str, Any]] = []

    def _parse_config_call(call: ast.Call) -> dict[str, Any]:
        cfg: dict[str, Any] = {"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": False}
        # Only recognize allowlisted Triton Config constructors — arbitrary helpers like `make_config(...)` stay dynamic!
        ctor_name = _ast_dotted_name(call.func)
        if ctor_name not in _ALLOWED_TRITON_CONFIG_CTORS:
            cfg["unparsed_or_dynamic"] = True
            return cfg
        # Triton Config signature: Config(kwargs, num_warps=4, num_stages=2, num_ctas=1, ...)
        # Track explicit positional/keyword presence separately from static value so `kwargs` NEVER overwrites a dynamic explicit arg (order-invariant; kills R12 P1-11!)
        explicit_warps_arg = False
        explicit_stages_arg = False
        kwargs_warps: int | None = None
        kwargs_stages: int | None = None
        has_star_kw_cfg = False
        # Stop positional parameter slot assignment upon encountering `*starred` arg (shifts all subsequent positional slots; kills R13 P2-09!)
        for arg_i, arg_node in enumerate(call.args):
            if isinstance(arg_node, ast.Starred):
                cfg["unparsed_or_dynamic"] = True
                break
            if arg_i == 0:
                if isinstance(arg_node, ast.Dict):
                    meta, d_dyn = _extract_dict_meta_checked(arg_node)
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            cfg["blocks"][bk] = bv
                        elif bk == "num_warps":
                            kwargs_warps = bv
                        elif bk == "num_stages":
                            kwargs_stages = bv
                    if d_dyn:
                        cfg["unparsed_or_dynamic"] = True
                else:
                    cfg["unparsed_or_dynamic"] = True
            elif arg_i == 1:
                explicit_warps_arg = True
                iv_w = _const_pos_int(arg_node)
                if iv_w is not None:
                    cfg["num_warps"] = iv_w
                else:
                    cfg["num_warps"] = None
                    cfg["unparsed_or_dynamic"] = True
            elif arg_i == 2:
                explicit_stages_arg = True
                iv_s = _const_pos_int(arg_node)
                if iv_s is not None:
                    cfg["num_stages"] = iv_s
                else:
                    cfg["num_stages"] = None
                    cfg["unparsed_or_dynamic"] = True
        for kw in call.keywords:
            if kw.arg is None:
                has_star_kw_cfg = True
                cfg["num_warps"] = None
                cfg["num_stages"] = None
                cfg["blocks"].clear()
                cfg["unparsed_or_dynamic"] = True
                continue
            if kw.arg == "kwargs":
                if isinstance(kw.value, ast.Dict):
                    meta, d_dyn = _extract_dict_meta_checked(kw.value)
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            cfg["blocks"][bk] = bv
                        elif bk == "num_warps":
                            kwargs_warps = bv
                        elif bk == "num_stages":
                            kwargs_stages = bv
                    if d_dyn:
                        cfg["unparsed_or_dynamic"] = True
                else:
                    cfg["unparsed_or_dynamic"] = True
            elif kw.arg in ("num_warps", "num_stages"):
                if kw.arg == "num_warps":
                    explicit_warps_arg = True
                else:
                    explicit_stages_arg = True
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    cfg[kw.arg] = iv
                else:
                    cfg[kw.arg] = None
                    cfg["unparsed_or_dynamic"] = True
            elif kw.arg in _BLOCK_PARAM_NAMES:
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    cfg["blocks"][kw.arg] = iv
                else:
                    cfg["blocks"].pop(kw.arg, None)
                    cfg["unparsed_or_dynamic"] = True
        if not has_star_kw_cfg:
            if not explicit_warps_arg and kwargs_warps is not None:
                cfg["num_warps"] = kwargs_warps
            if not explicit_stages_arg and kwargs_stages is not None:
                cfg["num_stages"] = kwargs_stages
        if cfg["num_warps"] is None and cfg["num_stages"] is None and not cfg["blocks"]:
            cfg["unparsed_or_dynamic"] = True
        return cfg

    for dec in decorators:
        if not isinstance(dec, ast.Call):
            continue
        dec_name = _ast_dotted_name(dec.func)
        if not _is_triton_config_decorator(dec_name):
            # Ignore arbitrary third-party decorators like `@other_library.configure(num_warps=32)` (kills R6 P1-15!)
            continue
        # Inspect explicit `configs=[...]` (e.g. `@triton.autotune(configs=[triton.Config(...), ...])`)
        seq_nodes: list[ast.AST] = []
        dynamic_configs_expr = False
        is_autotune_dec = dec_name in ("autotune", "triton.autotune", "tl.autotune", "triton.runtime.autotuner.autotune")
        if is_autotune_dec and dec.args:
            if isinstance(dec.args[0], (ast.List, ast.Tuple)):
                seq_nodes.append(dec.args[0])
            else:
                dynamic_configs_expr = True
        has_star_kwargs = False
        for kw in dec.keywords:
            if kw.arg is None:
                has_star_kwargs = True
            elif kw.arg == "configs":
                if isinstance(kw.value, (ast.List, ast.Tuple)):
                    seq_nodes.append(kw.value)
                else:
                    dynamic_configs_expr = True
        if has_star_kwargs and (is_autotune_dec or bool(seq_nodes)):
            dynamic_configs_expr = True
        for seq in seq_nodes:
            elts = getattr(seq, "elts", ())
            if len(elts) == 0:
                configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True, "empty_configs": True})
            for elt in elts:
                if isinstance(elt, ast.Call):
                    configs.append(_parse_config_call(elt))
                elif isinstance(elt, ast.Dict):
                    meta, has_dyn = _extract_dict_meta_checked(elt)
                    configs.append(
                        {
                            "blocks": {k: v for k, v in meta.items() if k in _BLOCK_PARAM_NAMES},
                            "num_warps": meta.get("num_warps"),
                            "num_stages": meta.get("num_stages"),
                            "unparsed_or_dynamic": bool(has_dyn or not meta),
                        }
                    )
                else:
                    configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
        if dynamic_configs_expr:
            configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})

        # Always inspect explicit direct kwargs (`num_warps`, `num_stages`, `triton_meta`, block params);
        # direct kwargs take precedence over `triton_meta` regardless of keyword order, clearing stale `triton_meta` candidates on dynamic override (kills R12 P2-08!)
        single: dict[str, Any] = {"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": False}
        direct_warps_set = False
        direct_stages_set = False
        direct_blocks_set: set[str] = set()
        tm_meta_warps: int | None = None
        tm_meta_stages: int | None = None
        tm_meta_blocks: dict[str, int] = {}
        for kw in dec.keywords:
            if kw.arg == "configs":
                continue
            if kw.arg is None:
                # `**dynamic_kwargs` can overwrite any static launch config! (kills R6 P2-10!)
                single["unparsed_or_dynamic"] = True
            elif kw.arg in ("num_warps", "num_stages"):
                if kw.arg == "num_warps":
                    direct_warps_set = True
                else:
                    direct_stages_set = True
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    single[kw.arg] = iv
                else:
                    single[kw.arg] = None
                    single["unparsed_or_dynamic"] = True
            elif kw.arg == "triton_meta":
                if not isinstance(kw.value, ast.Dict):
                    single["unparsed_or_dynamic"] = True
                else:
                    meta, meta_dyn = _extract_dict_meta_checked(kw.value)
                    if meta_dyn:
                        single["unparsed_or_dynamic"] = True
                    if meta.get("num_warps") is not None:
                        tm_meta_warps = meta["num_warps"]
                    if meta.get("num_stages") is not None:
                        tm_meta_stages = meta["num_stages"]
                    for bk, bv in meta.items():
                        if bk in _BLOCK_PARAM_NAMES:
                            tm_meta_blocks[bk] = bv
                    # Evaluate nested `triton_meta["configs"]` in exact Python dict key-override order (last key wins; `**unpack`/dynamic key clears earlier configs! Kills R11 P1-13!)
                    tm_configs: list[dict[str, Any]] = []
                    tm_configs_dynamic = False
                    for mk, mv in zip(kw.value.keys, kw.value.values):
                        if mk is None or not (isinstance(mk, ast.Constant) and isinstance(mk.value, str)):
                            tm_configs.clear()
                            tm_configs_dynamic = True
                            continue
                        if mk.value == "configs":
                            tm_configs = []
                            tm_configs_dynamic = False
                            if isinstance(mv, (ast.List, ast.Tuple)):
                                if len(mv.elts) == 0:
                                    tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True, "empty_configs": True})
                                for elt in mv.elts:
                                    if isinstance(elt, ast.Call):
                                        tm_configs.append(_parse_config_call(elt))
                                    elif isinstance(elt, ast.Dict):
                                        m2, m2_dyn = _extract_dict_meta_checked(elt)
                                        tm_configs.append(
                                            {
                                                "blocks": {k: v for k, v in m2.items() if k in _BLOCK_PARAM_NAMES},
                                                "num_warps": m2.get("num_warps"),
                                                "num_stages": m2.get("num_stages"),
                                                "unparsed_or_dynamic": bool(m2_dyn or not m2),
                                            }
                                        )
                                    else:
                                        tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
                            else:
                                tm_configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
                    configs.extend(tm_configs)
                    if tm_configs_dynamic:
                        configs.append({"blocks": {}, "num_warps": None, "num_stages": None, "unparsed_or_dynamic": True})
            elif kw.arg in _BLOCK_PARAM_NAMES:
                direct_blocks_set.add(kw.arg)
                iv = _const_pos_int(kw.value)
                if iv is not None:
                    single["blocks"][kw.arg] = iv
                else:
                    single["blocks"].pop(kw.arg, None)
                    single["unparsed_or_dynamic"] = True
        if not direct_warps_set and tm_meta_warps is not None:
            single["num_warps"] = tm_meta_warps
        if not direct_stages_set and tm_meta_stages is not None:
            single["num_stages"] = tm_meta_stages
        for bk, bv in tm_meta_blocks.items():
            if bk not in direct_blocks_set:
                single["blocks"][bk] = bv
        # Preserve `single["unparsed_or_dynamic"]` even when static `configs=[...]` is also present (kills R9 P1-17!)
        if single["num_warps"] is not None or single["num_stages"] is not None or single["blocks"] or single["unparsed_or_dynamic"]:
            configs.append(single)
    return configs
