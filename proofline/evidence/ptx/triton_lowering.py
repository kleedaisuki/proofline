from __future__ import annotations

import ast
import inspect
import math
import textwrap
from fractions import Fraction
from typing import Any

from proofline.evidence._fp_bounds import _fp_apply_rounding

# ---------------------------------------------------------------------------
# Triton AST Symbolic Verifier (Sequential Program-Order SSA, MATH-07/11/12/14/15)
# ---------------------------------------------------------------------------


def _ast_const_int(node: ast.AST, env: dict[str, dict[str, Any]], meta: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _ast_const_int(node.operand, env, meta)
        return -inner if inner is not None else None
    if isinstance(node, ast.Name):
        if node.id in env and env[node.id].get("const_int") is not None:
            return int(env[node.id]["const_int"])
        if node.id in meta:
            return int(meta[node.id])
    return None


def _ast_is_neginf_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        op = node.operand
        if isinstance(op, ast.Call) and isinstance(op.func, ast.Name) and op.func.id == "float" and len(op.args) == 1:
            a0 = op.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.strip().lower() == "inf":
                return True
        if isinstance(op, ast.Attribute) and op.attr == "inf":
            return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float" and len(node.args) == 1:
        a0 = node.args[0]
        if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.strip().lower() == "-inf":
            return True
    return False


def _ast_call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return ""


def _ast_is_int64_dtype_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("int64", "uint64"):
        return True
    if isinstance(node, ast.Name) and node.id in ("int64", "uint64"):
        return True
    return False


def _ast_is_int32_dtype_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr in ("int32", "uint32", "int16", "uint16", "int8", "uint8"):
        return True
    if isinstance(node, ast.Name) and node.id in ("int32", "uint32", "int16", "uint16", "int8", "uint8"):
        return True
    return False


def _ast_names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _ast_fp_dtype_arg(node: ast.AST) -> str | None:
    """Decode explicit Triton/PyTorch FP dtype argument in `.to(...)` / `tl.cast(...)` (#72 #3, #73 #4)."""
    raw: str | None = None
    if isinstance(node, ast.Attribute):
        raw = node.attr
    elif isinstance(node, ast.Name):
        raw = node.id
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        raw = node.value
    if not raw:
        return None
    low = raw.strip().lower()
    mapping = {
        "float16": "fp16",
        "fp16": "fp16",
        "half": "fp16",
        "bfloat16": "bf16",
        "bf16": "bf16",
        "float32": "fp32",
        "fp32": "fp32",
        "float": "fp32",
        "float64": "fp64",
        "fp64": "fp64",
        "double": "fp64",
        "float8e4nv": "fp8_e4m3",
        "float8e4b15": "fp8_e4m3",
        "float8_e4m3fn": "fp8_e4m3",
        "fp8_e4m3": "fp8_e4m3",
        "fp8": "fp8_e4m3",
        "float8e5": "fp8_e5m2",
        "float8_e5m2": "fp8_e5m2",
        "fp8_e5m2": "fp8_e5m2",
    }
    return mapping.get(low)


def _ast_pointer_elem_dtype(node: ast.AST | None) -> tuple[str | None, bool]:
    """Decode `tl.pointer_type(T)` / `pointer_type(T)`. Returns `(fp_dtype_or_None, is_pointer_type_call)` (#83 #7, #84 #4)."""
    if not isinstance(node, ast.Call):
        return None, False
    cn = _ast_call_name(node)
    if cn != "pointer_type":
        return None, False
    arg0 = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg in ("element_ty", "dtype", "ty")), None)
    if arg0 is None:
        return None, True
    return _ast_fp_dtype_arg(arg0), True


def _resolve_ptr_elem_dtype(
    ptr_node: ast.AST | None,
    bindings: dict[str, int],
    ssa_defs: dict[int, dict[str, Any]],
    default_dt: str,
) -> tuple[str | None, str | None]:
    """Resolve explicit destination/source pointer element FP dtype through casts, pointer arithmetic, and SSA (#83 #7, #84 #4)."""
    if ptr_node is None:
        return None, "missing pointer argument"

    def _trace(nd: ast.AST, bmap: dict[str, int], depth: int) -> tuple[str, str | None]:
        if depth > 30:
            return "err", "pointer dtype resolution recursion limit"
        if isinstance(nd, ast.Constant):
            return "offset", None
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sdef = ssa_defs.get(vid)
                if sdef is None:
                    return "default", None
                if sdef.get("ambiguous"):
                    # Check if any branch/loop RHS contains an explicit pointer cast -> fail-closed if ambiguous!
                    ex_list = list(sdef.get("extra_exprs") or [])
                    if sdef.get("expr") is not None:
                        ex_list.append(sdef["expr"])
                    casts_seen: set[str] = set()
                    for ex_nd in ex_list:
                        for sub in ast.walk(ex_nd):
                            if isinstance(sub, ast.Call) and _ast_call_name(sub) in ("pointer_type", "to", "cast"):
                                k, v = _trace(sub, sdef["bindings"], depth + 1)
                                if k == "err":
                                    return "err", v
                                if k == "cast" and v is not None:
                                    casts_seen.add(v)
                    if len(casts_seen) > 1:
                        return "err", f"branch/loop-ambiguous pointer_type casts on '{nd.id}'"
                    if len(casts_seen) == 1:
                        return "err", f"branch/loop-ambiguous pointer '{nd.id}' with pointer_type cast"
                    return "default", None
                if sdef.get("expr") is not None:
                    return _trace(sdef["expr"], sdef["bindings"], depth + 1)
            return "default", None
        if isinstance(nd, ast.BinOp):
            if isinstance(nd.op, (ast.Add, ast.Sub)):
                lk, lv = _trace(nd.left, bmap, depth + 1)
                rk, rv = _trace(nd.right, bmap, depth + 1)
                if lk == "err":
                    return "err", lv
                if rk == "err":
                    return "err", rv
                if lk == "cast" and rk == "cast":
                    if lv == rv:
                        return "cast", lv
                    return "err", f"conflicting pointer element dtypes ({lv} vs {rv})"
                if lk == "cast":
                    return "cast", lv
                if rk == "cast":
                    return "cast", rv
                return "default", None
            return "offset", None
        if isinstance(nd, ast.Call):
            cn = _ast_call_name(nd)
            if cn in ("arange", "program_id", "cdiv", "full", "zeros"):
                return "offset", None
            if cn == "to" and isinstance(nd.func, ast.Attribute):
                dt_arg = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg == "dtype"), None)
                p_dt, is_ptr_ty = _ast_pointer_elem_dtype(dt_arg)
                if is_ptr_ty:
                    if p_dt is not None:
                        return "cast", p_dt
                    return "err", "unresolved element dtype in .to(tl.pointer_type(...))"
                if dt_arg is not None:
                    if _ast_is_int64_dtype_arg(dt_arg) or _ast_is_int32_dtype_arg(dt_arg):
                        # Offset cast (e.g. `pid.to(tl.int64)`) inside `base + pid.to(tl.int64)`!
                        return "offset", None
                    return "err", "unresolved .to(...) cast on pointer expression"
                return "err", "missing dtype in .to(...) on pointer expression"
            if cn == "cast":
                dt_arg = nd.args[1] if len(nd.args) >= 2 else next((kw.value for kw in nd.keywords if kw.arg == "dtype"), None)
                p_dt, is_ptr_ty = _ast_pointer_elem_dtype(dt_arg)
                if is_ptr_ty:
                    if p_dt is not None:
                        return "cast", p_dt
                    return "err", "unresolved element dtype in tl.cast(..., tl.pointer_type(...))"
                if dt_arg is not None and (_ast_is_int64_dtype_arg(dt_arg) or _ast_is_int32_dtype_arg(dt_arg)):
                    return "offset", None
                return "err", "unresolved tl.cast(...) on pointer expression"
            if cn == "make_block_ptr":
                base_arg = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg == "base"), None)
                return _trace(base_arg, bmap, depth + 1) if base_arg is not None else ("default", None)
            if cn == "advance" and nd.args:
                return _trace(nd.args[0], bmap, depth + 1)
            return "default", None
        return "default", None

    kind, val = _trace(ptr_node, bindings, 0)
    if kind == "err":
        return None, val or "unresolved pointer element dtype"
    if kind == "cast" and val is not None:
        return val, None
    return default_dt, None


def _extract_triton_ast_unwrapped(kernel_obj: Any) -> tuple[Any, dict[str, Any], ast.FunctionDef | None, str | None]:
    """Unwrap Triton kernel wrapper chain and extract AST strictly from the unwrapped kernel (#72 #6, #84 #9)."""
    from proofline.graph.auto_custom import _unwrap_triton_jit

    jf, meta_defaults = _unwrap_triton_jit(kernel_obj)
    fn_def: ast.FunctionDef | None = None
    raw_src: str | None = None

    inner_fn = getattr(jf, "fn", None)
    if inspect.isfunction(inner_fn):
        try:
            raw_src = inspect.getsource(inner_fn)
        except (OSError, TypeError):
            raw_src = None
        if raw_src is None:
            inner_src = getattr(inner_fn, "_src", None)
            if isinstance(inner_src, str) and inner_src.strip():
                raw_src = inner_src
            else:
                # Only trust outer `jf.src` when `jf` is a genuine Triton JITFunction wrapper,
                # NEVER an arbitrary wrapper's `_src` merely sharing `inner_fn.__name__`! (#84 #9)
                is_real_triton_jit = (
                    type(jf).__module__.startswith("triton.")
                    and hasattr(jf, "signature")
                    and isinstance(getattr(jf, "src", None), str)
                )
                if is_real_triton_jit:
                    cand_src = getattr(jf, "src")
                    if cand_src.strip():
                        try:
                            cand_tree = ast.parse(textwrap.dedent(cand_src))
                            cand_fn = next((n for n in cand_tree.body if isinstance(n, ast.FunctionDef)), None)
                            if cand_fn is not None and cand_fn.name == inner_fn.__name__:
                                fn_def = cand_fn
                        except SyntaxError:
                            fn_def = None
    elif inspect.isfunction(jf):
        try:
            raw_src = inspect.getsource(jf)
        except (OSError, TypeError):
            raw_src = getattr(jf, "_src", None) if isinstance(getattr(jf, "_src", None), str) else None
    else:
        cand = getattr(jf, "_src", None)
        if isinstance(cand, str) and cand.strip():
            raw_src = cand

    if fn_def is None and isinstance(raw_src, str) and raw_src.strip():
        try:
            tree = ast.parse(textwrap.dedent(raw_src))
            fn_def = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        except SyntaxError:
            fn_def = None

    parsed_name = fn_def.name if fn_def is not None else None
    return jf, meta_defaults, fn_def, parsed_name


def _is_valid_neginf_where_cond(
    where_call: ast.Call,
    exp_node: ast.AST,
    operand_names: set[str],
    diff_names: set[str] | None = None,
) -> bool:
    """Verify `tl.where(cond, t_val, f_val)` explicitly guards `-inf` / `NaN` and does NOT select `exp(NaN)` (MATH-15, #73 #7)."""
    if len(where_call.args) < 3:
        return False
    cond, t_val, f_val = where_call.args[0], where_call.args[1], where_call.args[2]
    if isinstance(cond, ast.Constant):
        return False
    diff_set = diff_names or set()
    cond_names = _ast_names_in(cond)
    touches_operand = bool(cond_names & operand_names)
    touches_diff = bool(cond_names & diff_set)
    if not (touches_operand or touches_diff):
        return False
    exp_in_true = any(n is exp_node for n in ast.walk(t_val))
    exp_in_false = any(n is exp_node for n in ast.walk(f_val))
    if not (exp_in_true ^ exp_in_false):
        return False

    # Require explicit proven `-inf` / `NaN` / `isfinite` guard respecting IEEE-754 NaN comparison semantics!
    if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1:
        op = cond.ops[0]
        rhs_neg = _ast_is_neginf_literal(cond.comparators[0]) or _ast_is_neginf_literal(cond.left)
        if rhs_neg:
            # Comparing the DIFFERENCE `t = -inf - (-inf) = NaN` against `-inf`:
            # `NaN != -inf` is TRUE and `NaN == -inf` is FALSE -> NEITHER guards NaN! (#73 #7)
            other_side = cond.left if _ast_is_neginf_literal(cond.comparators[0]) else cond.comparators[0]
            other_names = _ast_names_in(other_side)
            if other_names & diff_set and not (other_names & operand_names):
                return False
            if not (other_names & operand_names):
                return False
            if isinstance(op, ast.Eq):
                return exp_in_false
            if isinstance(op, (ast.NotEq, ast.Gt)):
                return exp_in_true
            return False
        # Self-comparison on NaN-bearing difference (`t == t` is False for NaN; `t != t` is True for NaN)
        if isinstance(cond.left, ast.Name) and isinstance(cond.comparators[0], ast.Name):
            lid, rid = cond.left.id, cond.comparators[0].id
            if lid == rid and lid in diff_set:
                if isinstance(op, ast.Eq):
                    return exp_in_true
                if isinstance(op, ast.NotEq):
                    return exp_in_false
            # Equality of the two `-inf` operands `m_new == m_i` -> when equal (incl. -inf == -inf), fallback in `t_val`
            if isinstance(op, ast.Eq) and {lid, rid} <= operand_names and lid != rid:
                return exp_in_false
        return False

    if isinstance(cond, ast.Call):
        cn = _ast_call_name(cond)
        if cn == "isnan":
            return exp_in_false
        if cn == "isinf":
            # `isinf(NaN)` is FALSE -> `isinf(t)` does NOT guard `t = NaN`; only valid on `-inf` operands! (#73 #7)
            return exp_in_false and touches_operand
        if cn == "isfinite":
            return exp_in_true
    return False


def _lower_triton_expr_to_fp_ops(
    expr: ast.AST,
    bindings: dict[str, int],
    ssa_defs: dict[int, dict[str, Any]],
    dtype: str,
    input_bound: float,
    *,
    meta_map: dict[str, int] | None = None,
    dst_dtype: str | None = None,
    max_nodes: int = 128,
) -> tuple[list[dict[str, Any]] | None, bool, str | None]:
    """Lower a stored Triton Python AST expression using statement-ordered SSA bindings into an FP op-DAG (#72 #2/#3, #73 #4, #83 #5/#7, #84 #3–#7)."""
    ops: list[dict[str, Any]] = []
    # Each lowered slot is `(slot_name, slot_dtype, is_py_scalar)`
    vid_slots: dict[int, tuple[str, str, bool]] = {}
    param_slots: dict[str, tuple[str, str, bool]] = {}
    m_map = meta_map or {}
    _dt_rank = {"fp8_e5m2": 1, "fp8_e4m3": 1, "fp16": 2, "bf16": 2, "fp32": 3, "fp64": 4}

    def _promote_dt(d1: str, d2: str) -> str:
        return d1 if _dt_rank.get(d1, 3) >= _dt_rank.get(d2, 3) else d2

    def _emit(item: dict[str, Any], *, is_py_scalar: bool = False) -> tuple[str, str, bool]:
        if len(ops) >= max_nodes:
            raise OverflowError("DAG size limit")
        nm = f"t{len(ops)}"
        item["name"] = nm
        ops.append(item)
        return nm, str(item["dtype"]), is_py_scalar

    def _const_int_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> int | None:
        if depth > 20:
            return None
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int) and not isinstance(nd.value, bool):
            return int(nd.value)
        if isinstance(nd, ast.Name):
            if nd.id in m_map:
                return int(m_map[nd.id])
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_int_expr(sd["expr"], sd["bindings"], depth + 1)
            return None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.USub):
            iv = _const_int_expr(nd.operand, bmap, depth + 1)
            return (-iv) if iv is not None else None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, ast.UAdd):
            return _const_int_expr(nd.operand, bmap, depth + 1)
        if isinstance(nd, ast.BinOp):
            lv = _const_int_expr(nd.left, bmap, depth + 1)
            rv = _const_int_expr(nd.right, bmap, depth + 1)
            if lv is not None and rv is not None:
                if isinstance(nd.op, ast.Add):
                    return lv + rv
                if isinstance(nd.op, ast.Sub):
                    return lv - rv
                if isinstance(nd.op, ast.Mult):
                    return lv * rv
        return None

    def _const_bool_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> bool | None:
        if depth > 20:
            return None
        if isinstance(nd, ast.Constant) and isinstance(nd.value, bool):
            return bool(nd.value)
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_bool_expr(sd["expr"], sd["bindings"], depth + 1)
        return None

    def _const_fp_or_nonfinite(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> tuple[str, float | None]:
        """Classify a constant `other=` argument in `tl.load`: `('none'|'finite'|'nonfinite'|'unknown', val)`."""
        if depth > 20:
            return "unknown", None
        if isinstance(nd, ast.Constant):
            if nd.value is None:
                return "none", None
            if isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                fv = float(nd.value)
                return ("finite", fv) if math.isfinite(fv) else ("nonfinite", None)
            return "unknown", None
        if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.USub, ast.UAdd)):
            k, v = _const_fp_or_nonfinite(nd.operand, bmap, depth + 1)
            if k == "finite" and v is not None:
                return "finite", (-v if isinstance(nd.op, ast.USub) else v)
            return k, None
        if isinstance(nd, ast.Call) and _ast_call_name(nd) == "float" and len(nd.args) == 1:
            a0 = nd.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, (str, int, float)) and not isinstance(a0.value, bool):
                try:
                    fv = float(a0.value)
                except ValueError:
                    return "unknown", None
                return ("finite", fv) if math.isfinite(fv) else ("nonfinite", None)
        if isinstance(nd, ast.Attribute) and nd.attr in ("inf", "nan"):
            return "nonfinite", None
        if isinstance(nd, ast.Name):
            if nd.id in m_map:
                return "finite", float(m_map[nd.id])
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd and not sd.get("ambiguous") and sd.get("expr") is not None:
                    return _const_fp_or_nonfinite(sd["expr"], sd["bindings"], depth + 1)
        return "unknown", None

    def _infer_vec_width(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> int | None:
        if depth > 25:
            return None
        if isinstance(nd, ast.Name):
            vid = bmap.get(nd.id)
            if vid is not None:
                sd = ssa_defs.get(vid)
                if sd is not None:
                    vw = sd.get("vec_width")
                    if isinstance(vw, int) and vw >= 1:
                        return vw
                    if not sd.get("ambiguous") and sd.get("expr") is not None:
                        return _infer_vec_width(sd["expr"], sd["bindings"], depth + 1)
            return None
        if isinstance(nd, ast.Call):
            cn = _ast_call_name(nd)
            if cn == "arange" and len(nd.args) >= 2:
                lo_a = _const_int_expr(nd.args[0], bmap, depth + 1)
                hi_a = _const_int_expr(nd.args[1], bmap, depth + 1)
                if lo_a is not None and hi_a is not None and hi_a >= lo_a:
                    return int(hi_a - lo_a)
                return None
            if cn == "load":
                ptr_a = nd.args[0] if nd.args else next((kw.value for kw in nd.keywords if kw.arg in ("pointer", "ptr")), None)
                return _infer_vec_width(ptr_a, bmap, depth + 1) if ptr_a is not None else None
            if cn in ("full", "zeros") and nd.args:
                sh = nd.args[0]
                if isinstance(sh, (ast.Tuple, ast.List)) and sh.elts:
                    prod = 1
                    for el in sh.elts:
                        iv = _const_int_expr(el, bmap, depth + 1)
                        if iv is None or iv < 1:
                            return None
                        prod *= iv
                    return prod
                iv = _const_int_expr(sh, bmap, depth + 1)
                return iv if (iv is not None and iv >= 1) else None
            if cn == "to" and isinstance(nd.func, ast.Attribute):
                return _infer_vec_width(nd.func.value, bmap, depth + 1)
            if cn in ("cast", "exp", "exp2", "sqrt", "rsqrt", "sin", "cos", "log", "log2") and nd.args:
                return _infer_vec_width(nd.args[0], bmap, depth + 1)
            if cn in ("maximum", "minimum") and len(nd.args) >= 2:
                w0 = _infer_vec_width(nd.args[0], bmap, depth + 1)
                w1 = _infer_vec_width(nd.args[1], bmap, depth + 1)
                return max(w for w in (w0, w1) if w is not None) if (w0 is not None or w1 is not None) else None
            return None
        if isinstance(nd, ast.UnaryOp):
            return _infer_vec_width(nd.operand, bmap, depth + 1)
        if isinstance(nd, ast.BinOp):
            w0 = _infer_vec_width(nd.left, bmap, depth + 1)
            w1 = _infer_vec_width(nd.right, bmap, depth + 1)
            if w0 is not None and w1 is not None:
                return max(w0, w1)
            return w0 if w0 is not None else w1
        return None

    def _decode_downcast_rounding(rm_node: ast.AST | None) -> str:
        if rm_node is None or (isinstance(rm_node, ast.Constant) and rm_node.value is None):
            return "rn"
        if isinstance(rm_node, ast.Constant) and isinstance(rm_node.value, str):
            r_low = rm_node.value.strip().lower()
            rm_map = {"rtne": "rn", "rn": "rn", "rtz": "rz", "rz": "rz", "rtu": "rp", "rp": "rp", "rtd": "rm", "rm": "rm"}
            if r_low in rm_map:
                return rm_map[r_low]
            raise ValueError(f"unsupported fp_downcast_rounding={rm_node.value!r}")
        raise ValueError("unresolved non-constant fp_downcast_rounding in cast/.to")

    def _align_scalar_with_tensor(
        lv: str, ldt: str, l_sc: bool, rv: str, rdt: str, r_sc: bool,
    ) -> tuple[str, str, str, bool]:
        """Apply Triton scalar-tensor promotion: Python scalar adopts tensor dtype without promoting fp32->fp64 (#84 #7)."""
        if l_sc and r_sc:
            return lv, rv, _promote_dt(ldt, rdt), True
        if l_sc and not r_sc:
            op_dt = rdt
            if ldt != op_dt:
                lv, _, _ = _emit({"op": "cvt", "args": [lv], "dtype": op_dt}, is_py_scalar=False)
            return lv, rv, op_dt, False
        if r_sc and not l_sc:
            op_dt = ldt
            if rdt != op_dt:
                rv, _, _ = _emit({"op": "cvt", "args": [rv], "dtype": op_dt}, is_py_scalar=False)
            return lv, rv, op_dt, False
        return lv, rv, _promote_dt(ldt, rdt), False

    def _lower(node: ast.AST, cur_bindings: dict[str, int], depth: int = 0) -> tuple[str, str, bool]:
        if depth > 40:
            raise ValueError("recursion limit")

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            fv = float(node.value)
            if not math.isfinite(fv):
                raise ValueError("non-finite constant in stored expression")
            return _emit({"op": "input", "lo": fv, "hi": fv, "dtype": "fp64"}, is_py_scalar=True)

        if isinstance(node, ast.Name):
            vid = cur_bindings.get(node.id)
            if vid is not None:
                if vid in vid_slots:
                    return vid_slots[vid]
                sdef = ssa_defs.get(vid)
                if sdef is None or sdef.get("ambiguous") or sdef.get("expr") is None:
                    raise ValueError(f"branch/loop-ambiguous variable '{node.id}'")
                res = _lower(sdef["expr"], sdef["bindings"], depth + 1)
                vid_slots[vid] = res
                return res
            if node.id in m_map:
                fv = float(m_map[node.id])
                return _emit({"op": "input", "lo": fv, "hi": fv, "dtype": "fp64"}, is_py_scalar=True)
            if node.id in param_slots:
                return param_slots[node.id]
            res = _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": dtype}, is_py_scalar=False)
            param_slots[node.id] = res
            return res

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                sub_v, sub_dt, sub_sc = _lower(node.operand, cur_bindings, depth + 1)
                op_dt = sub_dt if sub_dt in ("fp16", "bf16", "fp32", "fp64") else dtype
                return _emit({"op": "sub", "args": [0.0, sub_v], "dtype": op_dt}, is_py_scalar=sub_sc)
            if isinstance(node.op, ast.UAdd):
                return _lower(node.operand, cur_bindings, depth + 1)
            raise ValueError("unsupported unary op")

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp_k = _const_int_expr(node.right, cur_bindings)
                if exp_k is None or exp_k < 0 or exp_k > 16:
                    raise ValueError(f"unsupported power exponent {exp_k!r}")
                lv, ldt, l_sc = _lower(node.left, cur_bindings, depth + 1)
                op_dt = ldt if ldt in ("fp16", "bf16", "fp32", "fp64") else dtype
                if exp_k == 0:
                    return _emit({"op": "input", "lo": 1.0, "hi": 1.0, "dtype": op_dt}, is_py_scalar=l_sc)
                if exp_k == 1:
                    return lv, op_dt, l_sc
                acc_v, acc_dt, acc_sc = lv, op_dt, l_sc
                for _ in range(exp_k - 1):
                    acc_v, acc_dt, acc_sc = _emit({"op": "mul", "args": [acc_v, lv], "dtype": op_dt}, is_py_scalar=l_sc)
                return acc_v, acc_dt, acc_sc
            lv, ldt, l_sc = _lower(node.left, cur_bindings, depth + 1)
            rv, rdt, r_sc = _lower(node.right, cur_bindings, depth + 1)
            lv, rv, op_dt, res_sc = _align_scalar_with_tensor(lv, ldt, l_sc, rv, rdt, r_sc)
            if isinstance(node.op, ast.Add):
                op_nm = "add"
            elif isinstance(node.op, ast.Sub):
                op_nm = "sub"
            elif isinstance(node.op, ast.Mult):
                op_nm = "mul"
            elif isinstance(node.op, ast.Div):
                op_nm = "div"
            else:
                raise ValueError(f"unsupported binop {type(node.op).__name__}")
            return _emit({"op": op_nm, "args": [lv, rv], "dtype": op_dt}, is_py_scalar=res_sc)

        if isinstance(node, ast.Call):
            cn = _ast_call_name(node)
            if cn == "load":
                if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
                    raise ValueError("starred/kwargs unpacking in tl.load")
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                ptr_arg = node.args[0] if len(node.args) >= 1 else (kw_m.get("pointer") or kw_m.get("ptr"))
                mask_arg = node.args[1] if len(node.args) >= 2 else kw_m.get("mask")
                other_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("other")
                pad_arg = kw_m.get("padding_option")
                if pad_arg is not None and not (isinstance(pad_arg, ast.Constant) and pad_arg.value in (None, "", "zero")):
                    raise ValueError("unmodeled padding_option in tl.load")
                load_dt, ptr_err = _resolve_ptr_elem_dtype(ptr_arg, cur_bindings, ssa_defs, dtype)
                if ptr_err is not None or load_dt is None:
                    raise ValueError(ptr_err or "unresolved pointer element dtype in tl.load")
                mask_val = _const_bool_expr(mask_arg, cur_bindings) if mask_arg is not None else None
                if other_arg is not None:
                    okind, oval = _const_fp_or_nonfinite(other_arg, cur_bindings)
                    if okind == "none":
                        if mask_val is False:
                            raise ValueError("tl.load with mask=False and undefined other=None")
                        return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)
                    if mask_val is True:
                        return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)
                    if okind == "nonfinite":
                        raise ValueError("non-finite other= in masked tl.load")
                    if okind == "finite" and oval is not None:
                        if mask_val is False:
                            raw_ov, _, _ = _emit({"op": "input", "lo": oval, "hi": oval, "dtype": "fp64"}, is_py_scalar=True)
                            return _emit({"op": "cvt", "args": [raw_ov], "dtype": load_dt}, is_py_scalar=False)
                        # Runtime mask can select either loaded value in `[-input_bound, input_bound]` or `cvt(other, load_dt)` (#84 #5)
                        st_ov = _fp_apply_rounding(
                            oval, oval, 0.0, 0.0, load_dt,
                            exact_point_candidate=True, exact_frac=Fraction(oval),
                        )
                        if not st_ov.domain_valid or st_ov.may_overflow:
                            raw_ov, _, _ = _emit({"op": "input", "lo": oval, "hi": oval, "dtype": "fp64"}, is_py_scalar=True)
                            return _emit({"op": "cvt", "args": [raw_ov], "dtype": load_dt}, is_py_scalar=False)
                        lo_w = min(-input_bound, oval)
                        hi_w = max(input_bound, oval)
                        ov_err = (st_ov.atol or 0.0) + (st_ov.rtol or 0.0) * abs(oval)
                        return _emit(
                            {"op": "input", "lo": lo_w, "hi": hi_w, "atol": ov_err, "dtype": load_dt},
                            is_py_scalar=False,
                        )
                    raise ValueError("unmodeled non-constant other= in tl.load")
                if mask_val is False:
                    raise ValueError("tl.load with mask=False and missing other=")
                return _emit({"op": "input", "lo": -input_bound, "hi": input_bound, "dtype": load_dt}, is_py_scalar=False)

            if cn in ("exp", "exp2", "sqrt", "rsqrt", "sin", "cos", "log", "log2") and len(node.args) == 1:
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                op_dt = dtype if a_sc else adt
                mapped = "ex2_approx" if cn == "exp2" else ("lg2" if cn == "log2" else cn)
                return _emit({"op": mapped, "args": [av], "dtype": op_dt}, is_py_scalar=False)

            if cn in ("maximum", "minimum") and len(node.args) == 2:
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                bv, bdt, b_sc = _lower(node.args[1], cur_bindings, depth + 1)
                av, bv, op_dt, res_sc = _align_scalar_with_tensor(av, adt, a_sc, bv, bdt, b_sc)
                return _emit({"op": "max" if cn == "maximum" else "min", "args": [av, bv], "dtype": op_dt}, is_py_scalar=res_sc)

            if cn == "sum" and len(node.args) >= 1:
                # Connected `tl.sum(x, axis=...)` lowered directly into the op-DAG so outer arithmetic is NEVER dropped! (#83 #5, #84 #3)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                allowed_kw = {"axis", "keep_dims", "dtype"}
                if any(k not in allowed_kw for k in kw_m) or any(kw.arg is None for kw in node.keywords):
                    raise ValueError("unsupported keyword argument in tl.sum")
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                k_lanes = _infer_vec_width(node.args[0], cur_bindings)
                if k_lanes is None or k_lanes < 1:
                    raise ValueError("unresolved reduction lane count for tl.sum")
                sum_dt = adt if not a_sc else dtype
                if "dtype" in kw_m:
                    dt_ov = _ast_fp_dtype_arg(kw_m["dtype"])
                    if dt_ov is None:
                        raise ValueError("unresolved dtype= in tl.sum")
                    sum_dt = dt_ov
                elif sum_dt in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2"):
                    sum_dt = "fp32"
                if k_lanes == 1:
                    if sum_dt != adt:
                        return _emit({"op": "cvt", "args": [av], "dtype": sum_dt}, is_py_scalar=False)
                    return av, adt, False
                return _emit({"op": "sum_reduce", "args": [av], "dtype": sum_dt, "reduction_len": k_lanes}, is_py_scalar=False)

            if cn in ("max", "min") and len(node.args) >= 1:
                # 1D reduction `tl.max(x, axis=...)` / `tl.min(x, axis=...)` preserves per-element range & error enclosure
                av, adt, a_sc = _lower(node.args[0], cur_bindings, depth + 1)
                return av, (dtype if a_sc else adt), False

            if cn == "to" and isinstance(node.func, ast.Attribute):
                av, _, _ = _lower(node.func.value, cur_bindings, depth + 1)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                if any(kw.arg is None for kw in node.keywords):
                    raise ValueError("kwargs unpacking in .to(...)")
                dt_arg = node.args[0] if len(node.args) >= 1 else kw_m.get("dtype")
                rm_arg = node.args[1] if len(node.args) >= 2 else kw_m.get("fp_downcast_rounding")
                bc_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("bitcast")
                if bc_arg is not None and _const_bool_expr(bc_arg, cur_bindings) is not False:
                    raise ValueError("bitcast=True in .to(...) is unmodeled")
                tgt_dt = _ast_fp_dtype_arg(dt_arg) if dt_arg is not None else None
                if tgt_dt is None:
                    raise ValueError("unresolved target FP dtype in .to(...)")
                rm = _decode_downcast_rounding(rm_arg)
                return _emit({"op": "cvt", "args": [av], "dtype": tgt_dt, "round_mode": rm}, is_py_scalar=False)

            if cn == "cast" and len(node.args) >= 2:
                av, _, _ = _lower(node.args[0], cur_bindings, depth + 1)
                kw_m = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
                if any(kw.arg is None for kw in node.keywords):
                    raise ValueError("kwargs unpacking in tl.cast(...)")
                rm_arg = node.args[2] if len(node.args) >= 3 else kw_m.get("fp_downcast_rounding")
                bc_arg = node.args[3] if len(node.args) >= 4 else kw_m.get("bitcast")
                if bc_arg is not None and _const_bool_expr(bc_arg, cur_bindings) is not False:
                    raise ValueError("bitcast=True in tl.cast(...) is unmodeled")
                tgt_dt = _ast_fp_dtype_arg(node.args[1])
                if tgt_dt is None:
                    raise ValueError("unresolved target FP dtype in tl.cast(...)")
                rm = _decode_downcast_rounding(rm_arg)
                return _emit({"op": "cvt", "args": [av], "dtype": tgt_dt, "round_mode": rm}, is_py_scalar=False)

            raise ValueError(f"unsupported call {cn!r}")

        raise ValueError(f"unsupported AST node {type(node).__name__}")

    try:
        root_v, root_dt, root_sc = _lower(expr, bindings, 0)
        # Apply implicit conversion to destination pointer element type when storing a different dtype or Python scalar (#83 #7, #84 #4)!
        if dst_dtype is not None and (root_dt != dst_dtype or root_sc):
            _emit({"op": "cvt", "args": [root_v], "dtype": dst_dtype}, is_py_scalar=False)
        return ops, True, None
    except (ValueError, OverflowError) as exc:
        return None, False, str(exc)
