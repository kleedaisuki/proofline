"""Canonical torch trace: value numbering, identities, CSE and live tensor metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from proofline._native.identities import AlgebraOp, Constant, Identity, simplify
from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.config import settings
from proofline.graph import meter as torch_meter
from proofline.graph.adjoints import (
    _gemm_hk_exact_compat,
    _sdpa_compulsory_bwd,
    _sdpa_io_exact_compat,
)
from proofline.graph.autodiff_bounds import (
    OpNode,
    _hong_kung_gemm_io,
    _hong_kung_sdpa_io,
    _infer_compute_dtype,
)
from proofline.graph.custom_ops import CustomOpCost, is_tracer_paused
from proofline.graph.operator_policy import work
from proofline.semantics.overload import OverloadEffects, overload_effects

_ALGEBRA: dict[str, AlgebraOp] = {
    "add": AlgebraOp.ADD,
    "sub": AlgebraOp.SUBTRACT,
    "mul": AlgebraOp.MULTIPLY,
    "div": AlgebraOp.DIVIDE,
    "true_divide": AlgebraOp.DIVIDE,
    **dict.fromkeys(("mm", "matmul", "bmm", "mv"), AlgebraOp.PRODUCT),
    **dict.fromkeys(("linear", "convolution", "_convolution"), AlgebraOp.AFFINE),
}
_CONSTANTS: dict[str | None, Constant] = {
    "zero": Constant.ZERO,
    "one": Constant.ONE,
    None: Constant.UNKNOWN,
}


def _storage_key(tensor: torch.Tensor) -> int:
    # Meta tensors can all have data_ptr 0. Storage identity is meaningful even
    # then, unlike the address or a value number shared by two equal expressions.
    try:
        return int(tensor.untyped_storage()._cdata)
    except (RuntimeError, NotImplementedError):
        return id(tensor)


def _freeze_arg(val: Any, vmap: dict[int, int]) -> Any:
    if torch.is_tensor(val):
        return ("T", vmap.get(id(val), id(val)))
    if isinstance(val, (int, float, bool, str, type(None), torch.dtype, torch.device, torch.memory_format)):
        return val
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_arg(x, vmap) for x in val)
    if isinstance(val, slice):
        return ("slice", val.start, val.stop, val.step)
    if isinstance(val, dict):
        return tuple(
            (str(k), _freeze_arg(v, vmap)) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        )
    return repr(val)


@dataclass
class _ValInfo:
    vn: int
    base_vn: int
    base_shape: tuple[int, ...]
    base_dtype: torch.dtype
    is_pure_reshape: bool
    const_kind: str | None  # "zero" | "one" | None
    producer_nid: int | None
    nbytes: int
    is_param: bool
    is_model_input: bool


def _record_activation(attrs: dict[str, Any], inputs: list[_ValInfo]) -> None:
    # Storage identity deduplicates reads. Sibling projections also need
    # value identity: a square transpose preserves shape and storage.
    for activation in inputs:
        if not activation.is_param and activation.const_kind is None:
            attrs["input_root_id"] = activation.base_vn
            attrs["input_root_sig"] = (activation.base_vn, activation.vn)
            return


class _CanonicalTraceMeter(TorchDispatchMode):
    """Traces PyTorch ops while eliminating zero/identity ops and hash-consing CSE duplicates."""

    def __init__(
        self, sm_sram_bytes: float, b_elem: int, input_requires_grad: bool, policy: RewritePolicy
    ) -> None:
        super().__init__()
        self.sm_sram_bytes = float(sm_sram_bytes)
        self.b_elem = int(b_elem)
        self.input_requires_grad = bool(input_requires_grad)
        self.policy: RewritePolicy = policy
        self.sdpa_backward_ratio: float = settings("graph")["sdpa_backward_ratio"]

        self._live_tensors: list[torch.Tensor] = []
        self._vinfo: dict[int, _ValInfo] = {}
        self._vn_lookup: dict[int, int] = {}
        self._intern_table: dict[Any, int] = {}
        self._cse_table: dict[Any, tuple[tuple[int, ...], int]] = {}
        self._next_vn: int = 1
        self.effect_roots: set[int] = set()
        self._external: set[int] = set()
        self._overwritten: set[int] = set()
        self._aliases: dict[int, dict[int, torch.Tensor]] | None = None

        self.nodes: list[OpNode] = []
        self.ext_inputs_bytes: dict[int, int] = {}
        self.param_bytes_by_vn: dict[int, int] = {}
        self.trainable_param_vns: set[int] = set()
        self.used_param_vns: set[int] = set()
        self.sparse_param_bytes_used: dict[int, int] = {}
        self.custom_ops_used: dict[str, int] = {}

        # Diagnostics of eliminated inefficiencies
        self.zero_identity_eliminated_flops: float = 0.0
        self.zero_identity_eliminated_ops: int = 0
        self.cse_eliminated_flops: float = 0.0
        self.cse_eliminated_ops: int = 0
        self.n_views: int = 0
        self.dynamic_ops_used: dict[str, int] = {}
        self.auto_inferred_ops: dict[str, str] = {}

    def _alloc_vn(self, key: Any | None = None) -> int:
        if key is not None:
            existing = self._intern_table.get(key)
            if existing is not None:
                return existing
        vn = self._next_vn
        self._next_vn += 1
        if key is not None:
            self._intern_table[key] = vn
        return vn

    def _bind_tensor(self, t: torch.Tensor, info: _ValInfo) -> _ValInfo:
        tid = id(t)
        if tid not in self._vinfo:
            self._live_tensors.append(t)
        if self._aliases is not None:
            self._aliases.setdefault(_storage_key(t), {})[tid] = t
        self._vinfo[tid] = info
        self._vn_lookup[tid] = info.vn
        return info

    def register_model_inputs(self, x: Any) -> None:
        for idx, t in enumerate(torch_meter._iter_tensors(x)):
            nb = torch_meter._tensor_nbytes(t)
            vn = self._alloc_vn(("model_input", idx, tuple(t.shape), str(t.dtype)))
            self._bind_tensor(
                t,
                _ValInfo(
                    vn=vn,
                    base_vn=vn,
                    base_shape=tuple(int(s) for s in t.shape),
                    base_dtype=t.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=None,
                    nbytes=nb,
                    is_param=False,
                    is_model_input=True,
                ),
            )
            self._external.add(id(t))
            self.ext_inputs_bytes[vn] = nb

    def register_params(self, model: nn.Module) -> float:
        tot = 0
        for idx, p in enumerate(list(model.parameters()) + list(model.buffers())):
            nb = torch_meter._tensor_nbytes(p)
            self._external.add(id(p))
            is_p = isinstance(p, nn.Parameter)
            vn = self._alloc_vn(("param" if is_p else "buffer", idx, id(p)))
            self._bind_tensor(
                p,
                _ValInfo(
                    vn=vn,
                    base_vn=vn,
                    base_shape=tuple(int(s) for s in p.shape),
                    base_dtype=p.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=None,
                    nbytes=nb,
                    is_param=is_p,
                    is_model_input=False,
                ),
            )
            if is_p:
                self.param_bytes_by_vn[vn] = nb
                if getattr(p, "requires_grad", False):
                    self.trainable_param_vns.add(vn)
                tot += nb
        return float(tot)

    def _get_info(self, t: torch.Tensor) -> _ValInfo:
        info = self._vinfo.get(id(t))
        if info is not None:
            return info
        nb = torch_meter._tensor_nbytes(t)
        vn = self._alloc_vn()
        return self._bind_tensor(
            t,
            _ValInfo(
                vn=vn,
                base_vn=vn,
                base_shape=tuple(int(s) for s in t.shape),
                base_dtype=t.dtype,
                is_pure_reshape=True,
                const_kind=None,
                producer_nid=None,
                nbytes=nb,
                is_param=False,
                is_model_input=False,
            ),
        )

    def _bind_const(self, t: torch.Tensor, kind: str) -> _ValInfo:
        shp = tuple(int(s) for s in t.shape)
        vn = self._alloc_vn(("const", kind, shp, str(t.dtype)))
        return self._bind_tensor(
            t,
            _ValInfo(
                vn=vn,
                base_vn=vn,
                base_shape=shp,
                base_dtype=t.dtype,
                is_pure_reshape=True,
                const_kind=kind,
                producer_nid=None,
                nbytes=0,
                is_param=False,
                is_model_input=False,
            ),
        )

    def _alias_from(self, out_t: torch.Tensor, src: _ValInfo) -> _ValInfo:
        shp = tuple(int(s) for s in out_t.shape)
        if src.const_kind is not None:
            return self._bind_const(out_t, src.const_kind)
        if shp == src.base_shape and out_t.dtype == src.base_dtype and src.is_pure_reshape:
            vn = src.base_vn
        else:
            vn = src.vn
        return self._bind_tensor(
            out_t,
            _ValInfo(
                vn=vn,
                base_vn=src.base_vn,
                base_shape=src.base_shape,
                base_dtype=src.base_dtype,
                is_pure_reshape=src.is_pure_reshape,
                const_kind=src.const_kind,
                producer_nid=src.producer_nid,
                nbytes=torch_meter._tensor_nbytes(out_t),
                is_param=src.is_param,
                is_model_input=src.is_model_input,
            ),
        )

    def _bind_output_values(
        self,
        outputs: list[torch.Tensor],
        values: tuple[int, ...],
        producer: int,
    ) -> None:
        for tensor, value in zip(outputs, values, strict=True):
            self._bind_tensor(
                tensor,
                _ValInfo(
                    vn=value,
                    base_vn=value,
                    base_shape=tuple(int(s) for s in tensor.shape),
                    base_dtype=tensor.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=producer,
                    nbytes=torch_meter._tensor_nbytes(tensor),
                    is_param=False,
                    is_model_input=False,
                ),
            )

    def _reuse_expression(self, key: Any, work: float, outputs: list[torch.Tensor]) -> bool:
        if key is None:
            return False
        cached: tuple[tuple[int, ...], int] | None = self._cse_table.get(key)
        if cached is None or len(cached[0]) != len(outputs):
            return False
        values, producer = cached
        if not self._overwritten.isdisjoint(values):
            return False
        self.cse_eliminated_flops += work
        self.cse_eliminated_ops += 1
        self._bind_output_values(outputs, values, producer)
        return True

    def _publish_expression(self, key: Any, outputs: list[torch.Tensor], producer: int) -> None:
        values: tuple[int, ...] = tuple(self._alloc_vn() for _ in outputs)
        self._bind_output_values(outputs, values, producer)
        # Value numbers survive DCE and reindexing. A sorted parent list alone
        # cannot distinguish (A @ B) @ C from A @ (B @ C) on square shapes.
        if self.nodes[producer].kind == "gemm":
            self.nodes[producer].attrs["out_vns"] = values
        if key is not None:
            self._cse_table[key] = (values, producer)

    def record_custom_op(self, cost: CustomOpCost, in_tensors: list[torch.Tensor], out: Any) -> None:
        if not cost.is_builtin_aten:
            self.custom_ops_used[cost.name] = self.custom_ops_used.get(cost.name, 0) + 1
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if cost.kernels == 0:
            self.n_views += 1
            if in_infos:
                for ot in out_tensors:
                    self._alias_from(ot, in_infos[0])
            return

        # CSE check on deterministic custom ops
        cse_key = (
            "custom_op",
            cost.name,
            tuple(inf.vn for inf in in_infos),
            tuple((tuple(int(s) for s in ot.shape), str(ot.dtype)) for ot in out_tensors),
            round(float(cost.flops_fwd), 2),
        )
        if "cse" not in self.policy.enabled or cost.name in self.policy.impure:
            cse_key = None
        if self._reuse_expression(cse_key, float(cost.flops_fwd), out_tensors):
            return

        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        for inf in in_infos:
            if inf.const_kind is None:
                in_bytes_dedup[inf.base_vn] = max(in_bytes_dedup.get(inf.base_vn, 0), inf.nbytes)
            if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                parent_ids.append(inf.producer_nid)
            if inf.is_param:
                has_param = True
                self.used_param_vns.add(inf.base_vn)
            elif inf.const_kind is None:
                any_act_input = True
                if not inf.is_model_input:
                    depends_only_on_raw_input = False

        w_fwd = float(cost.flops_fwd)
        q_in = float(cost.bytes_read) if cost.bytes_read is not None else float(sum(in_bytes_dedup.values()))
        out_bytes = (
            float(cost.bytes_write)
            if cost.bytes_write is not None
            else float(sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors))
        )
        q_fwd = q_in + out_bytes
        if cost.sram_hk_bytes_fwd is not None:
            q_hk_fwd = float(cost.sram_hk_bytes_fwd)
        elif cost.kind == "sdpa" and cost.extra_attrs:
            ea = cost.extra_attrs
            q_hk_fwd = _hong_kung_sdpa_io(
                int(ea.get("b_heads", 1)),
                int(ea.get("m", 1)),
                int(ea.get("n", 1)),
                int(ea.get("d", 64)),
                self.b_elem,
                q_fwd,
                self.sm_sram_bytes,
                bool(ea.get("is_causal", False)),
            )
        else:
            q_hk_fwd = q_fwd

        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_param
        w_bwd_dx = float(cost.bwd_dx_ratio) * w_fwd if req_grad_in else 0.0
        w_bwd_dw = float(cost.bwd_dw_ratio) * w_fwd if req_grad_param else 0.0
        q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0) or q_fwd

        act_save = float(sum(inf.nbytes for inf in in_infos if not inf.is_param and inf.const_kind is None))
        param_b = float(sum(inf.nbytes for inf in in_infos if inf.is_param))
        q_bwd_store = (
            out_bytes * (2.0 if req_grad_in else 1.0) + act_save + (param_b if req_grad_param else 0.0)
        )
        q_bwd_remat = out_bytes * (2.0 if req_grad_in else 1.0) + (param_b if req_grad_param else 0.0)

        node_attrs: dict[str, Any] = {
            "is_custom_op": not cost.is_builtin_aten,
            "act_in_bytes": act_save,
            "param_bytes": param_b,
            "out_bytes": out_bytes,
            "in_vns": tuple(inf.vn for inf in in_infos),
            "in_base_vns": tuple(inf.base_vn for inf in in_infos),
        }
        if cost.extra_attrs:
            node_attrs.update(cost.extra_attrs)
        _record_activation(node_attrs, in_infos)
        if cost.unit_flops is not None:
            node_attrs["unit_flops"] = dict(cost.unit_flops)

        nid = len(self.nodes)
        self.nodes.append(
            OpNode(
                id=nid,
                name=cost.name,
                kind=cost.kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=float(cost.serial_steps),
                tau_bwd=float(cost.serial_steps) if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )
        self._publish_expression(cse_key, out_tensors, nid)

    def _identity(
        self,
        short: str,
        kind: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        tensors: list[torch.Tensor],
        inputs: list[_ValInfo],
        output: torch.Tensor,
    ) -> _ValInfo | Literal["zero"] | None:
        """Translate ATen operands; the same algebra selects executable FX edits."""
        op: AlgebraOp | None = _ALGEBRA.get(short)
        left: _ValInfo = inputs[0]
        if op is None:
            if len(inputs) != 1 or left.const_kind != "zero" or not (
                short in self.policy.zero_preserving or kind in ("fft", "pool_interp")
                or short in ("sum", "mean", "cumsum")
            ):
                return None
            op = AlgebraOp.ZERO_PRESERVING
        if short == "div" and kwargs.get("rounding_mode") is not None:
            return None

        def same(index: int) -> bool:
            return tensors[index].shape == output.shape and tensors[index].dtype == output.dtype

        pair: bool = len(inputs) >= 2
        alpha: Any = kwargs.get("alpha", 1.0)
        if not isinstance(alpha, (int, float)):
            return None
        right: Constant = Constant.UNKNOWN
        if pair:
            right = _CONSTANTS[inputs[1].const_kind]
        elif len(args) > 1 and isinstance(args[1], (int, float)):
            if args[1] == 0:
                right = Constant.ZERO
            elif args[1] == 1:
                right = Constant.ONE
        decision: Identity = simplify(
            op, _CONSTANTS[left.const_kind], right, same(0), pair and same(1),
            pair and left.vn == inputs[1].vn, float(alpha),
            len(inputs) >= 3 and len(args) >= 3 and args[2] is not None and inputs[2].const_kind != "zero",
        )
        if decision == Identity.LEFT:
            return left
        if decision == Identity.RIGHT:
            return inputs[1]
        if decision == Identity.BIAS:
            return inputs[2]
        return "zero" if decision == Identity.ZERO else None

    def _record_write(self, tensor: torch.Tensor, producer: int) -> None:
        """Version real aliases but keep unrelated equal-valued tensors independent."""
        if self._aliases is None:
            # Pure programs need no storage index.
            self._aliases = {}
            for bound in self._live_tensors:
                self._aliases.setdefault(_storage_key(bound), {})[id(bound)] = bound
        aliases: dict[int, torch.Tensor] = self._aliases[_storage_key(tensor)]
        if not self._external.isdisjoint(aliases):
            self.effect_roots.add(producer)
        base: _ValInfo = self._get_info(tensor)
        if base.producer_nid != producer:
            # For operators that write arguments without returning them.
            self._bind_output_values([tensor], (self._alloc_vn(),), producer)
            base = self._get_info(tensor)
        for alias in aliases.values():
            if alias is tensor:
                continue
            self._bind_tensor(
                alias,
                _ValInfo(
                    vn=self._alloc_vn(),
                    base_vn=base.vn,
                    base_shape=base.base_shape,
                    base_dtype=base.base_dtype,
                    is_pure_reshape=False,
                    const_kind=None,
                    producer_nid=producer,
                    nbytes=torch_meter._tensor_nbytes(alias),
                    is_param=False,
                    is_model_input=False,
                ),
            )

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        kwargs = kwargs or {}
        if is_tracer_paused():
            return func(*args, **kwargs)
        fname = str(func)
        short = torch_meter._short_op_name(fname)
        out, handled_custom = torch_meter._dispatch_or_auto_synthesize(self, func, fname, short, args, kwargs)
        if handled_custom:
            return out
        kind = torch_meter._classify_op(fname)
        if kind == "prim":
            return out

        in_tensors = list(torch_meter._iter_tensors((args, kwargs)))
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        # Schema writes include out= overloads and mutations through views. A
        # storage update creates fresh value numbers for every alias, while RNG
        # consumption is observable even when its resulting tensor is discarded.
        effects: OverloadEffects = overload_effects(func)
        if effects.mutable or effects.seeded:
            # Snapshot before publishing an in-place result. A previous CSE
            # entry may describe the storage being overwritten by this call.
            destinations: list[torch.Tensor] = []
            for index, name in effects.writes:
                value: Any = args[index] if index < len(args) else kwargs.get(name)
                for target in torch_meter._iter_tensors(value):
                    destinations.append(target)
                    self._overwritten.add(self._get_info(target).base_vn)
            producer: int = len(self.nodes)
            work: float = float(torch_meter._op_flops(fname, kind, args, kwargs, out))
            self._emit_aten_node(short, kind, args, kwargs, in_tensors, in_infos, out_tensors, work, None)
            self.nodes[producer].attrs["effectful"] = True
            if effects.seeded:
                self.effect_roots.add(producer)
            for target in destinations:
                self._record_write(target, producer)
            return out

        # 1. Constant tensor factories (zeros / ones / full(0|1))
        if short in ("zeros", "zeros_like", "new_zeros"):
            for ot in out_tensors:
                self._bind_const(ot, "zero")
            return out
        if short in ("ones", "ones_like", "new_ones"):
            for ot in out_tensors:
                self._bind_const(ot, "one")
            return out
        if (
            short in ("full", "full_like", "new_full")
            and len(args) >= 2
            and isinstance(args[1], (int, float))
        ):
            fv = float(args[1])
            if fv == 0.0:
                for ot in out_tensors:
                    self._bind_const(ot, "zero")
                return out
            if fv == 1.0:
                for ot in out_tensors:
                    self._bind_const(ot, "one")
                return out

        # 2. Metadata views & zero-cost type/layout aliases (structural view value-numbering!)
        if kind == "view" or (
            short in ("_to_copy", "to", "type_as") and len(in_infos) == 1 and len(out_tensors) == 1
        ):
            self.n_views += 1
            if in_infos:
                src = in_infos[0]
                if src.const_kind is not None:
                    for ot in out_tensors:
                        self._bind_const(ot, src.const_kind)
                    return out

                is_pure_rs = src.is_pure_reshape and (
                    short in self.policy.pure_reshapes or short in ("_to_copy", "to", "type_as")
                )
                for idx, ot in enumerate(out_tensors):
                    shp = tuple(int(s) for s in ot.shape)
                    if is_pure_rs:
                        if shp == src.base_shape and ot.dtype == src.base_dtype and len(out_tensors) == 1:
                            ovn = src.base_vn
                        else:
                            ovn = self._alloc_vn(("pure_reshape", src.base_vn, shp, str(ot.dtype), idx))
                    else:
                        frozen_args = _freeze_arg(args[1:], self._vn_lookup)
                        frozen_kw = _freeze_arg(kwargs, self._vn_lookup)
                        ovn = self._alloc_vn(
                            ("view_op", short, src.vn, frozen_args, frozen_kw, idx, shp, str(ot.dtype))
                        )
                    self._bind_tensor(
                        ot,
                        _ValInfo(
                            vn=ovn,
                            base_vn=src.base_vn,
                            base_shape=src.base_shape,
                            base_dtype=src.base_dtype,
                            is_pure_reshape=is_pure_rs and len(out_tensors) == 1,
                            const_kind=None,
                            producer_nid=src.producer_nid,
                            nbytes=torch_meter._tensor_nbytes(ot),
                            is_param=src.is_param,
                            is_model_input=src.is_model_input,
                        ),
                    )
            return out

        raw_flops = float(torch_meter._op_flops(fname, kind, args, kwargs, out))

        # 3. Propagate constants across pad / cat / stack / flip / roll / repeat
        if "identities" in self.policy.enabled and len(out_tensors) == 1 and in_infos:
            ot = out_tensors[0]
            if short in (
                "cat",
                "stack",
                "flip",
                "roll",
                "repeat",
                "replication_pad1d",
                "replication_pad2d",
                "replication_pad3d",
                "reflection_pad1d",
                "reflection_pad2d",
                "reflection_pad3d",
            ):
                if all(inf.const_kind == "zero" for inf in in_infos):
                    self._bind_const(ot, "zero")
                    return out
                if all(inf.const_kind == "one" for inf in in_infos) and short not in ("cat", "stack"):
                    self._bind_const(ot, "one")
                    return out
            if short == "constant_pad_nd" and in_infos[0].const_kind == "zero":
                pad_val = args[2] if len(args) > 2 else kwargs.get("value", 0.0)
                if isinstance(pad_val, (int, float)) and float(pad_val) == 0.0:
                    self._bind_const(ot, "zero")
                    return out

            identity: _ValInfo | Literal["zero"] | None = self._identity(
                short,
                kind,
                args,
                kwargs,
                in_tensors,
                in_infos,
                ot,
            )
            if identity is not None:
                self.zero_identity_eliminated_flops += raw_flops
                self.zero_identity_eliminated_ops += 1
                if isinstance(identity, _ValInfo):
                    if identity.is_param:
                        self.used_param_vns.add(identity.base_vn)
                    self._alias_from(ot, identity)
                else:
                    self._bind_const(ot, identity)
                return out

        # 4. Structural Hash-Consing CSE / LICM for pure deterministic ops
        is_pure_op = (
            short not in self.policy.impure
            and not short.endswith("_")
            and short not in ("copy_", "scatter_add_", "index_put_")
        )
        cse_key: Any = None
        if "cse" in self.policy.enabled and is_pure_op and out_tensors:
            if (
                short in self.policy.commutative
                and len(args) >= 2
                and torch.is_tensor(args[0])
                and torch.is_tensor(args[1])
                and not kwargs
            ):
                pair = tuple(sorted((self._vinfo[id(args[0])].vn, self._vinfo[id(args[1])].vn)))
                frozen_args: Any = (pair, *_freeze_arg(args[2:], self._vn_lookup))
            else:
                frozen_args = _freeze_arg(args, self._vn_lookup)
            frozen_kw = _freeze_arg(kwargs, self._vn_lookup)
            out_sig = tuple((tuple(int(s) for s in t.shape), str(t.dtype)) for t in out_tensors)
            cse_key = ("aten_op", short, frozen_args, frozen_kw, out_sig)
            if self._reuse_expression(cse_key, raw_flops, out_tensors):
                return out

        self._emit_aten_node(short, kind, args, kwargs, in_tensors, in_infos, out_tensors, raw_flops, cse_key)
        return out

    def _emit_aten_node(
        self,
        short: str,
        kind: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        in_tensors: list[torch.Tensor],
        in_infos: list[_ValInfo],
        out_tensors: list[torch.Tensor],
        raw_flops: float,
        cse_key: Any,
    ) -> None:
        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        sparse_vn_bytes: tuple[int, int] | None = None
        if kind == "embedding" and len(in_infos) >= 2 and len(in_tensors) >= 2:
            w_inf, idx_inf = in_infos[0], in_infos[1]
            w_t, idx_t = in_tensors[0], in_tensors[1]
            emb_dim = int(w_t.shape[-1]) if w_t.dim() >= 2 else 1
            gathered_b = min(w_inf.nbytes, int(idx_t.numel()) * emb_dim * int(w_t.element_size()))
            in_bytes_dedup[w_inf.base_vn] = gathered_b
            if idx_inf.const_kind is None:
                in_bytes_dedup[idx_inf.base_vn] = idx_inf.nbytes
            for inf in in_infos:
                if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                    parent_ids.append(inf.producer_nid)
            if w_inf.is_param:
                has_param = True
                prev_sp = self.sparse_param_bytes_used.get(w_inf.base_vn, 0)
                self.sparse_param_bytes_used[w_inf.base_vn] = min(w_inf.nbytes, prev_sp + gathered_b)
                sparse_vn_bytes = (w_inf.base_vn, gathered_b)
            any_act_input = idx_inf.const_kind is None
            depends_only_on_raw_input = idx_inf.is_model_input
        else:
            for inf in in_infos:
                if inf.const_kind is None:
                    in_bytes_dedup[inf.base_vn] = max(in_bytes_dedup.get(inf.base_vn, 0), inf.nbytes)
                if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                    parent_ids.append(inf.producer_nid)
                if inf.is_param:
                    has_param = True
                    self.used_param_vns.add(inf.base_vn)
                elif inf.const_kind is None:
                    any_act_input = True
                    if not inf.is_model_input:
                        depends_only_on_raw_input = False

        out_bytes = sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors)
        q_in = sum(in_bytes_dedup.values())
        q_fwd = float(q_in + out_bytes)

        has_trainable_param = any(
            inf.is_param and inf.base_vn in self.trainable_param_vns for inf in in_infos
        )
        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_trainable_param
        has_any_grad = bool(req_grad_in or req_grad_param)
        q_hk_fwd = q_fwd
        q_hk_bwd = 0.0
        w_fwd = raw_flops
        w_bwd_dx = w_fwd if req_grad_in else 0.0
        w_bwd_dw = w_fwd if req_grad_param else 0.0

        compute_dtype = _infer_compute_dtype(kind, in_tensors, out_tensors)
        act_in_bytes = float(
            sum(inf.nbytes for inf in in_infos if not inf.is_param and inf.const_kind is None)
        )
        param_in_bytes = float(sum(inf.nbytes for inf in in_infos if inf.is_param))
        trainable_param_in_bytes = float(
            sum(inf.nbytes for inf in in_infos if inf.is_param and inf.base_vn in self.trainable_param_vns)
        )
        node_attrs: dict[str, Any] = {
            "act_in_bytes": act_in_bytes,
            "param_bytes": param_in_bytes,
            "out_bytes": float(out_bytes),
            "compute_dtype": compute_dtype,
            "in_vns": tuple(inf.vn for inf in in_infos),
            "in_base_vns": tuple(inf.base_vn for inf in in_infos),
            "in_shapes": tuple(tuple(int(s) for s in t.shape) for t in in_tensors),
        }
        if sparse_vn_bytes is not None:
            node_attrs["sparse_param_vn_bytes"] = sparse_vn_bytes
        _record_activation(node_attrs, in_infos)
        if any(t.is_complex() for t in in_tensors) or any(t.is_complex() for t in out_tensors):
            node_attrs["is_complex"] = True

        act_save = 0.0 if (not has_any_grad or short in ("add", "sub", "rsub", "neg", "clone", "copy_")) else act_in_bytes
        if not has_any_grad:
            q_bwd_remat = 0.0
            q_bwd_store = 0.0
        else:
            q_bwd_remat = float(out_bytes) + (act_in_bytes if req_grad_in else 0.0) + trainable_param_in_bytes
            q_bwd_store = q_bwd_remat + act_save
            q_hk_bwd = q_bwd_store

        if kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            vt = in_tensors[2] if len(in_tensors) >= 3 else kt
            ot = out_tensors[0] if out_tensors else vt
            b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
            kv_tot = torch_meter._prod(kt.shape[:-2]) if kt.dim() >= 2 else b_h
            batch_s = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
            h_q = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h)
            h_kv = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot) if kt.dim() >= 3 else int(h_q))
            n_q, d_q = int(qt.shape[-2]), int(qt.shape[-1])
            n_kv = int(kt.shape[-2])
            d_v = int(vt.shape[-1]) if vt.dim() >= 1 else d_q
            b_q, b_k, b_v, b_o = (
                float(qt.element_size()),
                float(kt.element_size()),
                float(vt.element_size()),
                float(ot.element_size()),
            )
            is_causal = bool(kwargs.get("is_causal", False)) or (
                len(args) > 5 and isinstance(args[5], bool) and args[5]
            )
            node_attrs.update(
                {
                    "batch": int(batch_s),
                    "b_heads": int(b_h),
                    "h_q": h_q,
                    "h_kv": h_kv,
                    "n_q": n_q,
                    "n_kv": n_kv,
                    "d_head": d_q,
                    "d_qk": d_q,
                    "d_v": d_v,
                    "b_q": b_q,
                    "b_k": b_k,
                    "b_v": b_v,
                    "b_o": b_o,
                    "is_causal": is_causal,
                    "bottom_right": False,
                    "q_carries_grad": bool(req_grad_in),
                    "k_carries_grad": bool(req_grad_in),
                    "v_carries_grad": bool(req_grad_in),
                }
            )
            w_bwd_dx = self.sdpa_backward_ratio * w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0
            q_hk_fwd = max(
                q_fwd,
                _sdpa_io_exact_compat(
                    batch_s, h_q, h_kv, n_q, n_kv, d_q, d_v, b_q, b_k, b_v, b_o,
                    self.sm_sram_bytes, causal=is_causal, bottom_right=False, backward=False,
                ),
            )
            if req_grad_in:
                q_bwd_remat = _sdpa_compulsory_bwd(
                    batch_s, h_q, h_kv, n_q, n_kv, d_q, d_v, b_q, b_k, b_v, b_o,
                    is_causal, False, True, True, True, allow_saved_p=False,
                )
                q_bwd_store = _sdpa_compulsory_bwd(
                    batch_s, h_q, h_kv, n_q, n_kv, d_q, d_v, b_q, b_k, b_v, b_o,
                    is_causal, False, True, True, True, allow_saved_p=True,
                )
                q_hk_bwd = _sdpa_io_exact_compat(
                    batch_s, h_q, h_kv, n_q, n_kv, d_q, d_v, b_q, b_k, b_v, b_o,
                    self.sm_sram_bytes, causal=is_causal, bottom_right=False,
                    g_q=True, g_k=True, g_v=True, backward=True, allow_saved_p=False,
                )
            else:
                q_bwd_remat = 0.0
                q_bwd_store = 0.0
                q_hk_bwd = 0.0
        elif kind == "gemm" and len(in_tensors) >= 2:
            t0, t1 = in_tensors[0], in_tensors[1]
            inf0, inf1 = in_infos[0], in_infos[1]
            if short in ("addmm", "baddbmm") and len(in_tensors) >= 3:
                t0, t1 = in_tensors[1], in_tensors[2]
                inf0, inf1 = in_infos[1], in_infos[2]
            if short == "linear":
                m = int(t0.numel() // max(1, t0.shape[-1]))
                k = int(t0.shape[-1])
                n = int(t1.shape[0])
                batch = 1
                node_attrs["has_bias"] = len(in_tensors) >= 3 and args[2] is not None
                node_attrs["is_linear"] = True
            elif short in ("bmm", "baddbmm") and t0.dim() >= 3 and t1.dim() >= 3:
                batch, m, k = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
                n = int(t1.shape[2])
            elif t0.dim() >= 2 and t1.dim() >= 2:
                batch = int(torch_meter._prod(t0.shape[:-2])) if t0.dim() > 2 else 1
                m = int(t0.shape[-2]) if batch > 1 else int(t0.numel() // max(1, t0.shape[-1]))
                k = int(t0.shape[-1])
                n = int(t1.shape[-1])
            else:
                batch, m, k, n = 1, 1, 1, 1
            b_a = float(t0.element_size())
            b_b = float(t1.element_size())
            b_c = float(out_tensors[0].element_size()) if out_tensors else max(b_a, b_b)
            aliased_ab = bool(inf0.base_vn == inf1.base_vn)
            a_pfrac = 1.0 if inf0.is_param else 0.0
            b_pfrac = 1.0 if inf1.is_param else 0.0
            g_a = bool(req_grad_in if not inf0.is_param else (inf0.base_vn in self.trainable_param_vns))
            g_b = bool(req_grad_in if not inf1.is_param else (inf1.base_vn in self.trainable_param_vns))
            node_attrs.update(
                {
                    "batch": batch,
                    "m": m,
                    "k": k,
                    "n": n,
                    "b_a": b_a,
                    "b_b": b_b,
                    "b_c": b_c,
                    "aliased_ab": aliased_ab,
                    "output_materialized": True,
                    "g_a": g_a,
                    "g_b": g_b,
                    "a_param_fraction": a_pfrac,
                    "b_param_fraction": b_pfrac,
                }
            )
            if has_param and short in ("mm", "matmul", "addmm"):
                node_attrs["is_linear"] = True
                if short == "addmm":
                    node_attrs["has_bias"] = True
            q_hk_fwd = max(
                q_fwd,
                _gemm_hk_exact_compat(
                    m, n, k, batch, b_a, b_b, b_c, self.sm_sram_bytes,
                    aliased_ab=aliased_ab, output_materialized=True, g_a=g_a, g_b=g_b,
                    a_param_fraction=a_pfrac, b_param_fraction=b_pfrac, backward=False,
                ),
            )
            if not (g_a or g_b):
                q_bwd_remat = 0.0
                q_bwd_store = 0.0
                q_hk_bwd = 0.0
                w_bwd_dx = 0.0
                w_bwd_dw = 0.0
            else:
                if not req_grad_param and short in ("bmm", "mm", "matmul", "baddbmm"):
                    w_bwd_dx = (1.0 if aliased_ab else 2.0) * w_fwd if req_grad_in else 0.0
                    w_bwd_dw = 0.0
                q_a, q_b, q_c = float(inf0.nbytes), float(inf1.nbytes), float(out_bytes)
                if aliased_ab:
                    q_bwd_remat = q_c + q_a
                    q_bwd_store = q_c + 2.0 * q_a
                else:
                    q_bwd_remat = q_c + (q_a if g_a else 0.0) + (q_b if g_b else 0.0)
                    q_bwd_store = q_bwd_remat + (q_b if g_a else 0.0) + (q_a if g_b else 0.0)
                q_hk_bwd = max(
                    q_bwd_store,
                    _gemm_hk_exact_compat(
                        m, n, k, batch, b_a, b_b, b_c, self.sm_sram_bytes,
                        aliased_ab=aliased_ab, output_materialized=True, g_a=g_a, g_b=g_b,
                        a_param_fraction=a_pfrac, b_param_fraction=b_pfrac, backward=True,
                    ),
                )
        elif kind == "conv" and len(in_tensors) >= 2:
            q_hk_bwd = q_bwd_store if has_any_grad else 0.0
            x, w = in_tensors[0], in_tensors[1]
            ot = out_tensors[0] if out_tensors else None
            groups = int(kwargs.get("groups", args[6] if len(args) > 6 and isinstance(args[6], int) else 1))
            if x.dim() == 4 and w.dim() == 4 and ot is not None and ot.dim() == 4:
                stride = kwargs.get("stride", args[3] if len(args) > 3 else (1, 1))
                sh, sw = (stride, stride) if isinstance(stride, int) else (int(stride[0]), int(stride[1]))
                node_attrs.update(
                    {
                        "batch": int(x.shape[0]),
                        "c_in": int(x.shape[1]),
                        "c_out": int(w.shape[0]),
                        "kh": int(w.shape[2]),
                        "kw": int(w.shape[3]),
                        "h_out": int(ot.shape[2]),
                        "w_out": int(ot.shape[3]),
                        "stride_h": sh,
                        "stride_w": sw,
                        "groups": groups,
                        "has_bias": len(in_tensors) >= 3 and args[2] is not None,
                    }
                )
        elif kind == "reduce":
            w_bwd_dx = work("reduce_dx", forward=w_fwd) if req_grad_in else 0.0
            w_bwd_dw = work("reduce_dw", forward=w_fwd) if req_grad_param else 0.0

        nid = len(self.nodes)
        self.nodes.append(
            OpNode(
                id=nid,
                name=short,
                kind=kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=1.0,
                tau_bwd=1.0 if has_any_grad else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
                compute_dtype=compute_dtype,
            )
        )

        self._publish_expression(cse_key, out_tensors, nid)
