"""Lower synthesized reductions to standalone Triton source and check their tile laws."""

from __future__ import annotations

import ast
import math
from dataclasses import replace
from typing import Any

from proofline._utils import sanitize_json, strict_int
from proofline.discovery.loop_ir import (
    Binary,
    Compare,
    Const,
    Gather,
    IndexVar,
    IRNode,
    Reduce,
    Select,
    Unary,
    Var,
    bound_axes,
    eval_loop_ir_cpu,
    free_indices,
    ir_from_dict,
)
from proofline.discovery.loop_ir import output_index_order as order
from proofline.discovery.monoid_policy import (
    POLICIES,
    Default,
    MonoidPolicy,
    flag_value,
    seed_value,
    target_options,
    tile_extent,
)
from proofline.discovery.monoid_synth import _align, _device, _tile_eval, _walk

__all__ = [
    "emit_monoid_triton_kernel", "verify_tiled_monoid_cpu", "format_monoid_emit_report",
]

_CENTER = "polynomial_centering_shift"
_PRODUCT = "product_monoid"
_FAMILIES = (_CENTER, _PRODUCT, "exp_shift_gauge", "logsumexp_gauge")


def _integer(value, name, minimum=1, maximum=2**31 - 1):
    return strict_int(value, name, min_val=minimum, max_val=maximum)


def _decode(data):
    if not isinstance(data, dict) or data.get("exact_monoid_found", True) is not True:
        raise ValueError("An exact monoid is required")
    spec = data.get("monoid_spec", data)
    try:
        return _Plan(spec)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("Malformed monoid specification") from exc


class _Plan:
    """Keep the logical state order independent of the generated pointer names."""

    def __init__(self, spec):
        self.family = spec["family"]
        self.center = self.family == _CENTER
        self.axis = spec["reduction_axis"]
        self.out = tuple(spec["out_indices"])
        self.epi = ir_from_dict(spec["epilogue_ir"])
        self.names = tuple(spec["state_vars"])
        branches = spec["branches"]
        if (self.family not in _FAMILIES or not isinstance(branches, list) or not branches
                or (len(branches) > 1) != (self.family == _PRODUCT)
                or not isinstance(spec["out_indices"], (list, tuple))
                or len(set(self.out)) != len(self.out) or set(self.out) != free_indices(self.epi)
                or self.axis in bound_axes(self.epi)):
            raise ValueError("Invalid family, branches or output axes")
        IndexVar(self.axis)
        self.groups = []
        self.layout = {}
        self.initial = {}
        self.count = None
        nodes = [self.epi]
        for branch in branches:
            score = ir_from_dict(branch["score_ir"])
            rows = tuple(a for a in order(score) if a != self.axis)
            if self.axis not in free_indices(score) or self.axis in bound_axes(score):
                raise ValueError("Invalid score reduction axis")
            nodes.append(score)
            if self.center:
                n, mean, moment = self.names
                self.layout.update({n: (), mean: rows, moment: rows})
                self.groups.append((score, mean, []))
                self.count = ir_from_dict(branch["count_ir"])
                continue
            peak = branch["m_var"]
            self.layout[peak] = rows
            if branch.get("offset_ir") is not None:
                self.initial[peak] = ir_from_dict(branch["offset_ir"])
            terms = []
            for acc in branch["accumulators"]:
                name = acc["name"]
                weight = ir_from_dict(acc["value_ir"])
                axes = tuple(acc["indices"])
                if (set(axes) != (set(rows) | free_indices(weight)) - {self.axis}
                        or self.axis in bound_axes(weight)):
                    raise ValueError("Inconsistent accumulator axes")
                self.layout[name] = axes
                if acc.get("init_ir") is not None:
                    self.initial[name] = ir_from_dict(acc["init_ir"])
                terms.append((name, weight))
                nodes.append(weight)
            if not terms:
                raise ValueError("Missing accumulators")
            self.groups.append((score, peak, terms))
        if tuple(self.layout) != self.names or len(self.names) != sum(
                3 if self.center else 1 + len(t) for _, _, t in self.groups):
            raise ValueError("Invalid state tuple")
        for name, axes in self.layout.items():
            Var(name, axes)
            if name in self.initial and not free_indices(self.initial[name]) <= set(axes):
                raise ValueError("Initializer axes mismatch")
        nodes.extend(self.initial.values())
        self.inputs = {}
        self.integers = set()
        self.axes = {self.axis}
        for root in nodes:
            self.axes.update(free_indices(root) | bound_axes(root))
            for v in _walk(root):
                if isinstance(v, (Var, Gather)):
                    if v.name in self.layout:
                        if root is not self.epi or v.indices != self.layout[v.name]:
                            raise ValueError("Invalid state reference")
                        continue
                    shape = list(v.indices)
                    if isinstance(v, Gather):
                        shape.insert(v.axis, self.axis)
                        self.integers.update(i.name for i in _walk(v.gather_idx) if isinstance(i, Var))
                    if self.inputs.setdefault(v.name, shape) != shape:
                        raise ValueError("Conflicting input layouts")
        if not set(self.names).intersection(v.name for v in _walk(self.epi) if isinstance(v, Var)):
            raise ValueError("Epilogue does not use the state")

    def reference(self):
        """Expand state reads into full-axis reductions, independent of the merge law."""
        definitions = {}
        for score, peak, terms in self.groups:
            if self.center:
                n, mean, moment = self.names
                definitions[n] = Reduce("sum", self.axis, Const(1))
                definitions[mean] = Binary("div", Reduce("sum", self.axis, score), definitions[n])
                diff = Binary("sub", score, definitions[mean])
                definitions[moment] = Reduce("sum", self.axis, Unary("square", diff))
                continue
            m = Reduce("max", self.axis, score)
            if peak in self.initial:
                m = Binary("max", m, self.initial[peak])
            definitions[peak] = m
            def scaled(x):
                return Select(Compare("gt", m, Const(-math.inf)),
                              Unary("exp", Binary("sub", x, m)), Const(0))
            for name, weight in terms:
                total = Reduce("sum", self.axis, Binary("mul", scaled(score), weight))
                if name in self.initial:
                    extra = Binary("mul", scaled(self.initial[peak]), self.initial[name])
                    total = Binary("add", total, extra)
                definitions[name] = total

        def expand(node):
            if isinstance(node, Var) and node.name in definitions:
                return definitions[node.name]
            return replace(node, **{k: expand(v) for k, v in vars(node).items()
                                    if isinstance(v, IRNode)})
        return expand(self.epi)


def verify_tiled_monoid_cpu(monoid_spec, dim_sizes, *, tile_size=None, split_chunks=None,
                            seed=Default.CONFIGURED) -> dict[str, Any]:
    """Compare a streaming fold and a balanced fold to an untiled FP32 evaluation."""
    p = _decode(monoid_spec)
    policy: MonoidPolicy = POLICIES["policy"]
    tile_size = policy.fold_tile if tile_size is None else _integer(tile_size, "tile_size")
    split_chunks = policy.fold_shards if split_chunks is None else _integer(split_chunks, "split_chunks")
    seed = seed_value(seed)
    if not isinstance(dim_sizes, dict) or not p.axes <= dim_sizes.keys():
        raise ValueError("Missing dimension sizes")
    dims = {IndexVar(k).name: _integer(v, k) for k, v in dim_sizes.items()}
    size = dims[p.axis]
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    def shape(axes):
        return tuple(dims[a] for a in axes)

    inputs = {}
    for name, axes in p.inputs.items():
        if name in p.integers:
            inputs[name] = torch.randint(size, shape(axes), generator=rng, device="cpu")
        elif isinstance(p.count, Var) and name == p.count.name:
            inputs[name] = torch.tensor(float(size), dtype=torch.float32, device="cpu")
        elif not axes:
            # Scalar parameters can occur inside roots or logarithms.
            inputs[name] = torch.tensor(policy.tile_input_scale, dtype=torch.float32, device="cpu")
        else:
            inputs[name] = torch.randn(shape(axes), generator=rng, device="cpu",
                                       dtype=torch.float32) * policy.tile_input_scale

    def full(node, axes, env):
        return _align(eval_loop_ir_cpu(node, env, dims), order(node), axes).expand(shape(axes))

    reference = full(p.reference(), p.out, inputs)
    peaks = {peak for _, peak, _ in p.groups} if not p.center else set()

    def identity(seed_state=False):
        state = {}
        for name, axes in p.layout.items():
            if seed_state and name in p.initial:
                state[name] = full(p.initial[name], axes, inputs)
            else:
                state[name] = torch.full(shape(axes), -math.inf if name in peaks else 0.,
                                         dtype=torch.float32, device="cpu")
        return state

    def tile(start, length):
        def read(node, axes):
            x = _tile_eval(node, p.axis, start, length, inputs, dims)
            return _align(x, order(node), axes + (p.axis,))
        state = {}
        for score, peak, terms in p.groups:
            rows = p.layout[peak]
            x = read(score, rows)
            if p.center:
                mean = x.mean(-1)
                moment = (x - mean.unsqueeze(-1)).square().sum(-1)
                return dict(zip(p.names, (x.new_tensor(length), mean, moment)))
            m = state[peak] = x.amax(-1)
            high = m.unsqueeze(-1)
            weights = torch.where(high > -math.inf, (x - high).exp(), 0.)
            for name, value in terms:
                axes = p.layout[name]
                w = _align(weights, rows + (p.axis,), axes + (p.axis,))
                state[name] = (w * read(value, axes)).sum(-1)
        return state

    def merge(left, right):
        if p.center:
            n, mu, m2 = p.names
            total = left[n] + right[n]
            ratio = right[n] / total.clamp_min(1)
            delta = right[mu] - left[mu]
            return {n: total, mu: left[mu] + delta * ratio,
                    m2: left[m2] + right[m2] + delta.square() * left[n] * ratio}
        result = {}
        for _, peak, terms in p.groups:
            a, b = left[peak], right[peak]
            m = result[peak] = torch.maximum(a, b)
            u = torch.where(a > -math.inf, (a - m).exp(), 0.)
            v = torch.where(b > -math.inf, (b - m).exp(), 0.)
            for name, _ in terms:
                axes = p.layout[peak], p.layout[name]
                result[name] = left[name] * _align(u, *axes) + right[name] * _align(v, *axes)
        return result

    def fold(lo, hi):
        state = identity(lo == 0)
        for start in range(lo, hi, tile_size):
            state = merge(state, tile(start, min(tile_size, hi - start)))
        return state

    def check(state):
        actual = full(p.epi, p.out, {**inputs, **state})
        error = (actual.double() - reference.double()).abs()
        rms = (error.square().mean() / reference.double().square().mean().clamp_min(1e-60)).sqrt()
        ok = torch.isfinite(error).all() & (error <= POLICIES["policy"].parity_tolerance * reference.abs().clamp_min(1)).all()
        return bool(ok), error.max().item(), rms.item()

    verified, maximum, rms = check(fold(0, size))
    # Empty trailing shards are identities, so avoid allocating them.
    count = min(split_chunks, size)
    states = [fold(i * size // count, (i + 1) * size // count) for i in range(count)]
    while len(states) > 1:
        states = [merge(a, b) for a, b in zip(states[::2], states[1::2])] + (
            states[-1:] if len(states) % 2 else [])
    split_ok, split_max, _ = check(states[0])
    return sanitize_json(dict(verified=verified, max_abs_diff=maximum, rms_rel_err=rms,
                              split_verified=split_ok, split_max_abs_diff=split_max,
                              tile_size=tile_size, split_chunks=split_chunks))

_INF = "float('-inf')"
_OPS = dict(add="+", sub="-", mul="*", div="/", lt="<", le="<=", gt=">", ge=">",
            eq="==", ne="!=")


class _Emitter:
    """One output coordinate per lane, with a second dimension for the tile."""

    def __init__(self, plan, config, summary):
        self.p = plan
        self.config = config
        self.summary = summary
        self.lines = []
        self.dim = {a: f"D{i}" for i, a in enumerate(sorted(plan.axes))}
        self.ptr = {a: f"X{i}" for i, a in enumerate(plan.inputs)}
        self.state = {a: f"s{i}" for i, a in enumerate(plan.names)}
        self.peaks = {m for _, m, _ in plan.groups} if not plan.center else set()
        self.r = self.dim[plan.axis]
        self.total = " * ".join(self.dim[a] for a in plan.out) or "1"
        self.serial = 0
        self.level = 0

    def line(self, text=""):
        self.lines.append("    " * self.level + text if text else "")

    def temp(self, expr):
        self.serial += 1
        name = f"v{self.serial}"
        self.line(f"{name} = {expr}")
        return name

    def expr(self, node, coords, tiled=False):
        """Lower arbitrary named-axis loads and nested reductions using lexical coordinates."""
        def child(n):
            return self.expr(n, coords, tiled)

        if isinstance(node, Const):
            return repr(node.value) if math.isfinite(node.value) else f"float('{node.value}')"
        if isinstance(node, IndexVar):
            return coords[node.name]
        if isinstance(node, (Var, Gather)):
            if node.name in self.state:
                return self.state[node.name]
            indices = [coords[a] for a in node.indices]
            mask = "valid" if tiled else "live"
            if isinstance(node, Gather):
                idx = self.temp(f"tl.cast({child(node.gather_idx)}, tl.int64)")
                indices.insert(node.axis, idx)
                mask += f" & ({idx} >= 0) & ({idx} < {self.r})"
            offset = "0"
            for a, idx in zip(self.p.inputs[node.name], indices):
                offset = f"({offset} * {self.dim[a]} + {idx})"
            base = "zero2" if tiled else "zero1"
            dtype = "int64" if node.name in self.p.integers else "float32"
            return self.temp(f"tl.load({self.ptr[node.name]} + {base} + {offset}, "
                             f"mask={mask}, other=0).to(tl.{dtype})")
        if isinstance(node, Reduce):
            init = dict(sum="0.0", prod="1.0", max=_INF, min="float('inf')")[node.op]
            shape = "(BLOCK_OUT, BLOCK_R)" if tiled else "(BLOCK_OUT,)"
            acc = self.temp(f"tl.full({shape}, {init}, tl.float32)")
            index = f"i{self.serial}"
            self.line(f"for {index} in range(0, {self.dim[node.axis]}):")
            self.level += 1
            val = self.expr(node.body, {**coords, node.axis: index}, tiled)
            rhs = {"sum": f"{acc} + {val}", "prod": f"{acc} * {val}",
                   "max": f"tl.maximum({acc}, {val})", "min": f"tl.minimum({acc}, {val})"}
            self.line(f"{acc} = {rhs[node.op]}")
            self.level -= 1
            return acc
        if isinstance(node, Select):
            cond, yes, no = map(child, (node.cond, node.true_val, node.false_val))
            return self.temp(f"tl.where({cond} != 0, {yes}, {no})")
        if isinstance(node, (Binary, Compare)):
            x, y = child(node.lhs), child(node.rhs)
            if node.op in _OPS:
                return self.temp(f"({x} {_OPS[node.op]} {y})")
            fn = dict(max="tl.maximum", min="tl.minimum", pow="libdevice.pow")[node.op]
            return self.temp(f"{fn}({x}, {y})")
        if isinstance(node, Unary):
            x = child(node.arg)
            rhs = dict(neg=f"(-{x})", square=f"({x} * {x})", relu=f"tl.maximum({x}, 0.0)",
                       silu=f"({x} * tl.sigmoid({x}))", tanh=f"libdevice.tanh({x})",
                       gelu=f"(0.5 * {x} * (1.0 + tl.erf({x} * 0.7071067811865476)))")
            return self.temp(rhs.get(node.op, f"tl.{node.op}({x})"))
        raise ValueError("Unsupported expression")

    def law(self):
        args = [f"{side}{i}" for side in "ab" for i in range(len(self.state))]
        self.line("@triton.jit")
        self.line(f"def _merge({', '.join(args)}):")
        self.level = 1
        if self.p.center:
            self.line("n = a0 + b0")
            self.line("ratio = b0 / tl.maximum(n, 1.0)")
            self.line("delta = b1 - a1")
            self.line("mu = a1 + delta * ratio")
            self.line("m2 = a2 + b2 + delta * delta * a0 * ratio")
            self.line("return n, mu, m2")
        else:
            results = []
            for _, _, terms in self.p.groups:
                i = len(results)
                self.line(f"m_prev = a{i}")
                self.line(f"m_next = b{i}")
                self.line("m_new = tl.maximum(m_prev, m_next)")
                for scale, m in (("alpha", "m_prev"), ("beta", "m_next")):
                    self.line(f"{scale} = tl.where({m} > {_INF}, "
                              f"tl.math.exp2(({m} - m_new) * 1.4426950408889634), 0.0)")
                results.append(self.temp("m_new"))
                for _ in terms:
                    j = len(results)
                    results.append(self.temp(f"a{j} * alpha + b{j} * beta"))
            self.line("return " + ", ".join(results))
        self.level = 0
        self.line()

    def initialize(self, partial):
        for name, reg in self.state.items():
            init = _INF if name in self.peaks else "0.0"
            self.line(f"{reg} = tl.full((BLOCK_OUT,), {init}, tl.float32)")
            if name in self.p.initial:
                x = self.expr(self.p.initial[name], self.coords)
                cond = "live & (part == 0)" if partial else "live"
                self.line(f"{reg} = tl.where({cond}, {x}, {reg})")

    def stream(self, partial, replay):
        if replay:
            self.line("# Saved output and statistics are read once per output block.")
            self.line("saved_output = tl.load(Out + out, mask=live, other=0.0).to(tl.float32)")
            for i, reg in enumerate(self.state.values()):
                self.line(f"{reg} = tl.load(Summary + {i} * total + out, mask=live, other=0.0)")
        else:
            self.initialize(partial)
        self.line("zero2 = tl.full((BLOCK_OUT, BLOCK_R), 0, tl.int64)")
        self.line("for start in range(lo, hi, BLOCK_R):")
        self.level += 1
        self.line("r = start + tl.arange(0, BLOCK_R)")
        self.line("valid = live[:, None] & (r[None, :] < hi)")
        coords = {a: f"{c}[:, None]" for a, c in self.coords.items()}
        coords[self.p.axis] = "r[None, :]"
        values = []
        for i, (score, peak, terms) in enumerate(self.p.groups):
            x = self.expr(score, coords, True)
            pad = "0.0" if self.p.center else _INF
            self.line(f"score{i} = tl.where(valid, {x}, {pad}).to(tl.float32)")
            if replay:
                if self.p.center:
                    self.line(f"centered = score{i} - s1[:, None]")
                else:
                    normalizer = self.state[peak]
                    self.line(f"recomputed{i} = tl.where(valid & ({normalizer}[:, None] > {_INF}), "
                              f"tl.math.exp2((score{i} - {normalizer}[:, None]) * 1.4426950408889634), 0.0)")
                continue
            if self.p.center:
                self.line("count = tl.sum(valid.to(tl.float32), axis=1)")
                self.line("mean = tl.sum(score0, axis=1) / tl.maximum(count, 1.0)")
                self.line("d = tl.where(valid, score0 - mean[:, None], 0.0)")
                values.extend(["count", "mean", "tl.sum(d * d, axis=1)"])
            else:
                high = self.temp(f"tl.max(score{i}, axis=1)")
                values.append(high)
                w = self.temp(f"tl.where({high}[:, None] > {_INF}, "
                              f"tl.math.exp2((score{i} - {high}[:, None]) * 1.4426950408889634), 0.0)")
                for _, weight in terms:
                    val = self.expr(weight, coords, True)
                    values.append(self.temp(f"tl.sum(tl.where(valid, {w} * {val}, 0.0), axis=1)"))
        if replay:
            self.line("# Insert the epilogue VJP here, then accumulate input gradients.")
        else:
            regs = ", ".join(self.state.values())
            self.line(f"{regs} = _merge({regs}, {', '.join(values)})")
        self.level -= 1

    def kernel(self, mode):
        partial, combine, replay = mode == "split_partial", mode == "split_combine", mode == "backward_remat"
        args = list(self.ptr.values())
        if partial or combine:
            args.append("Workspace")
        if not partial:
            args.extend(["Out", "Summary"])
        args.extend(f"{d}: tl.constexpr" for d in self.dim.values())
        if partial or combine:
            args.extend(["NUM_SPLITS: tl.constexpr", "PAD: tl.constexpr"])
        args.extend(["BLOCK_R: tl.constexpr", "BLOCK_OUT: tl.constexpr"])
        self.line("@triton.jit")
        self.line(f"def monoid_{mode}_kernel({', '.join(args)}):")
        self.level = 1
        self.line(f"total = {self.total}")
        self.line("out = tl.program_id(0).to(tl.int64) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)")
        self.line("live = out < total")
        self.line("zero1 = tl.full((BLOCK_OUT,), 0, tl.int64)")
        self.coords = {}
        stride = "1"
        for i, axis in enumerate(reversed(self.p.out)):
            self.coords[axis] = f"o{i}"
            self.line(f"o{i} = (out // ({stride})) % {self.dim[axis]}")
            stride += " * " + self.dim[axis]
        if combine:
            self.line("part = tl.arange(0, PAD)")
            self.line("valid = live[:, None] & (part[None, :] < NUM_SPLITS)")
            self.line("offset = part[None, :].to(tl.int64) * total + out[:, None]")
            parts = []
            for i, name in enumerate(self.state):
                pad = _INF if name in self.peaks else "0.0"
                parts.append(self.temp(f"tl.load(Workspace + {i} * NUM_SPLITS * total + offset, "
                                       f"mask=valid, other={pad})"))
            self.line(f"{', '.join(self.state.values())} = tl.reduce(({', '.join(parts)}), "
                      "axis=1, combine_fn=_merge)")
        else:
            if partial:
                self.line("part = tl.program_id(1).to(tl.int64)")
                self.line(f"lo = part * {self.r} // NUM_SPLITS")
                self.line(f"hi = (part + 1) * {self.r} // NUM_SPLITS")
            else:
                self.line("lo = 0")
                self.line(f"hi = {self.r}")
            self.stream(partial, replay)
        if partial:
            for i, reg in enumerate(self.state.values()):
                self.line(f"tl.store(Workspace + ({i} * NUM_SPLITS + part) * total + out, {reg}, mask=live)")
        elif not replay:
            self.line("# pi(state)")
            result = self.expr(self.p.epi, self.coords)
            self.line(f"tl.store(Out + out, {result}, mask=live)")
            self.line("if Summary is not None:")
            self.level += 1
            for i, reg in enumerate(self.state.values()):
                self.line(f"tl.store(Summary + {i} * total + out, {reg}, mask=live)")
            self.level -= 1
        self.level = 0
        self.line()

    def source(self, split: bool, backward: bool, num_splits: int) -> str:
        self.line('"""Generated for contiguous tensors. Workspace and summary use FP32 planes."""')
        self.line("import triton")
        self.line("import triton.language as tl")
        self.line("from triton.language.extra.cuda import libdevice")
        self.line()
        self.law()
        self.kernel("online_forward")
        if split:
            self.kernel("split_partial")
            self.kernel("split_combine")
        if backward:
            self.kernel("backward_remat")
        cfg = self.config
        source = "\n".join(self.lines)
        source += f'''

INPUTS = {self.p.inputs!r}
OUTPUT_AXES = {self.p.out!r}
STATE = {self.p.names!r}
SAVE_SUMMARY = {self.summary!r}
OPTIONS = dict(BLOCK_R={cfg["block_r"]}, BLOCK_OUT={cfg["block_out"]},
               num_warps={cfg["num_warps"]}, num_stages={cfg["num_stages"]})


def _prepare(inputs, dims, output, summary):
    sizes = tuple(dims[k] for k in {tuple(self.dim)!r})
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Expected positive integer dimensions")
    if not output.is_cuda or not output.is_contiguous() or tuple(output.shape) != tuple(
            dims[k] for k in OUTPUT_AXES):
        raise ValueError("Expected contiguous CUDA output with matching axes")
    for name, axes in INPUTS.items():
        x = inputs[name]
        if (not x.is_contiguous() or x.device != output.device or
                tuple(x.shape) != tuple(dims[k] for k in axes)):
            raise ValueError(f"Invalid input {{name}}")
    if summary is None and SAVE_SUMMARY:
        summary = output.new_empty(()).float().new_empty((len(STATE), output.numel()))
    if summary is not None:
        _buffer(summary, output, len(STATE))
    return [inputs[k] for k in INPUTS], sizes, summary, triton.cdiv(output.numel(), OPTIONS["BLOCK_OUT"])


def _buffer(tensor, output, planes):
    if (tensor.device != output.device or not tensor.is_contiguous() or
            str(tensor.dtype) != "torch.float32" or tensor.numel() < planes * output.numel()):
        raise ValueError("Expected contiguous FP32 storage on the output device")


def launch_monoid_online(inputs, dims, output, summary=None):
    args, sizes, summary, blocks = _prepare(inputs, dims, output, summary)
    monoid_online_forward_kernel[(blocks,)](*args, output, summary, *sizes, **OPTIONS)
    return output, summary
'''
        if split:
            source += f'''

def launch_monoid_split(inputs, dims, output, summary=None, *, num_splits={num_splits}, workspace=None):
    if type(num_splits) is not int or not 1 <= num_splits <= 65535:
        raise ValueError("Invalid split count")
    pad = triton.next_power_of_2(num_splits)
    if pad * OPTIONS["BLOCK_OUT"] > 1048576:
        raise ValueError("Split tile exceeds Triton tensor limit")
    args, sizes, summary, blocks = _prepare(inputs, dims, output, summary)
    if workspace is None:
        workspace = output.new_empty(()).float().new_empty((len(STATE), num_splits, output.numel()))
    _buffer(workspace, output, len(STATE) * num_splits)
    meta = (*sizes, num_splits, pad)
    monoid_split_partial_kernel[(blocks, num_splits)](*args, workspace, *meta, **OPTIONS)
    monoid_split_combine_kernel[(blocks,)](*args, workspace, output, summary, *meta, **OPTIONS)
    return output, summary
'''
        ast.parse(source)
        return source


def emit_monoid_triton_kernel(discovery_or_spec, gpu=None, *, dtype=None, block_r=None,
                               block_out=None, num_warps=None, num_stages=None, split_axis=Default.CONFIGURED,
                               emit_backward_remat=Default.CONFIGURED, verify_cpu=Default.CONFIGURED,
                               seed=Default.CONFIGURED, num_splits=None) -> dict[str, Any]:
    """Generate source without importing a device runtime or invoking a solver."""
    p = _decode(discovery_or_spec)
    gpu, dtype = target_options(gpu, dtype)
    device = _device(gpu, dtype)
    policy: MonoidPolicy = POLICIES["policy"]
    config: dict[str, int] = {}
    for key, value in (("block_r", block_r), ("block_out", block_out), ("num_warps", num_warps)):
        config[key] = getattr(policy, key) if value is None else tile_extent(value, key)
    if config["block_r"] * config["block_out"] > 1048576:
        raise ValueError("Tile exceeds Triton tensor limit")
    config["num_stages"] = policy.num_stages if num_stages is None else _integer(num_stages, "num_stages")
    split: bool = flag_value(split_axis, "split_axis")
    backward: bool = flag_value(emit_backward_remat, "emit_backward_remat")
    verify: bool = flag_value(verify_cpu, "verify_cpu")
    num_splits = policy.num_splits if num_splits is None else _integer(num_splits, "num_splits", 1, 65535)
    seed = seed_value(seed)
    proof = discovery_or_spec.get("z3_proof") or {}
    cut = discovery_or_spec.get("remat_min_cut") or {}
    if not isinstance(proof, dict) or not isinstance(cut, dict):
        raise ValueError("Invalid discovery metadata")
    if proof.get("available", True) and proof.get("associativity_proved") is False:
        split = False
    save = cut.get("recommended_save_set")
    save_summary: bool = "summary" in cut["saved_tensors"] if "saved_tensors" in cut else save == "summary_and_output"
    code = _Emitter(p, config, save_summary).source(split, backward, num_splits)
    dims = {a: policy.reduction_probe_extent if a == p.axis else policy.tile_probe_extent for a in sorted(p.axes)}
    parity = verify_tiled_monoid_cpu(discovery_or_spec, dims, seed=seed) if verify else None
    return sanitize_json(dict(
        kind="monoid_triton_emit", device=device.name, arch=device.arch, dtype=dtype,
        family=p.family, reduction_axis=p.axis, tile_config=config, split_axis_enabled=split,
        backward_remat_emitted=backward, ast_valid=True, code=code, cpu_tiled_parity=parity,
        provenance=dict(state_vars=list(p.names), out_indices=list(p.out),
                        recommended_save_set=save, associativity_proved=proof.get("associativity_proved"),
                        cpu_dim_sizes=dims if verify else None, seed=seed,
                        source="discovery" if "monoid_spec" in discovery_or_spec else "monoid_spec")))


def format_monoid_emit_report(report: dict[str, Any]) -> str:
    """Summarize static checks separately from sampled CPU parity."""
    if not isinstance(report, dict) or report.get("kind") != "monoid_triton_emit":
        raise ValueError("Expected a monoid emission report")
    parity = report["cpu_tiled_parity"]
    lines = [
        f"Monoid Triton emit | {report['device']} ({report['arch']}) {report['dtype']}",
        f"{report['family']} | reduction axis {report['reduction_axis']}",
        " | ".join(f"{k}={v}" for k, v in report["tile_config"].items()),
        f"AST valid={report['ast_valid']} | split axis={report['split_axis_enabled']} | "
        f"backward remat={report['backward_remat_emitted']}",
    ]
    if parity is None:
        lines.append("CPU tiled parity skipped")
    else:
        lines.append(f"CPU tiled verified={parity['verified']} max_abs_diff={parity['max_abs_diff']} "
                     f"split_verified={parity['split_verified']} split_max_abs_diff={parity['split_max_abs_diff']}")
    return "\n".join(lines)
