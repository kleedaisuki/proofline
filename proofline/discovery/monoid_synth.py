"""Structural synthesis of streaming reductions and bounded numerical probes.

Proofs concern real-valued merge laws. Traffic and roofline estimates are
analytical, whereas parity and approximation errors use sampled CPU inputs.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import reduce
from time import perf_counter
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

from proofline._utils import sanitize_json, strict_float, strict_int
from proofline.config import settings
from proofline.discovery.loop_ir import (
    Binary,
    Const,
    Gather,
    IndexVar,
    IRNode,
    Reduce,
    Select,
    Unary,
    Var,
    bound_axes,
    collect_vars,
    eval_loop_ir_cpu,
    find_hbm_bottleneck_tensors,
    format_ir,
    free_indices,
    inline_lets,
    ir_from_dict,
    node_hash,
    parse_index_expr,
    substitute,
)
from proofline.discovery.loop_ir import output_index_order as order
from proofline.discovery.monoid_policy import (
    NONLINEAR_OPS,
    POLICIES,
    Default,
    MonoidPolicy,
    flag_value,
    seed_value,
    target_options,
)
from proofline.hardware.devices import GPU, dtype_bytes, parse_device_spec

__all__ = [
    "discover_online_algorithm", "verify_monoid_z3", "solve_remat_min_cut",
    "discover_approximate_fallback", "format_monoid_report",
]

_EXP = "exp_shift_gauge"
_LOG = "logsumexp_gauge"
_PRODUCT = "product_monoid"
_CENTER = "polynomial_centering_shift"


def _walk(node):
    yield node
    for child in vars(node).values():
        if isinstance(child, IRNode):
            yield from _walk(child)


def _is(node, cls, op):
    return isinstance(node, cls) and node.op == op


def _terms(node, op):
    if _is(node, Binary, op):
        yield from _terms(node.lhs, op)
        yield from _terms(node.rhs, op)
    else:
        yield node


def _fold(op, terms):
    return reduce(lambda a, b: Binary(op, a, b), terms)


def _canonical(node):
    if isinstance(node, Binary) and node.op in ("add", "mul"):
        return _fold(node.op, sorted(map(_canonical, _terms(node, node.op)), key=node_hash))
    changes = {k: _canonical(v) for k, v in vars(node).items() if isinstance(v, IRNode)}
    return replace(node, **changes) if changes else node


def _key(node):
    return node_hash(_canonical(node))


def _positive(x, name):
    value = strict_float(x, name)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _device(gpu, dtype):
    if isinstance(gpu, str):
        gpu, count = parse_device_spec(gpu)
        if count != 1:
            raise ValueError("Expected a single GPU")
    if not isinstance(gpu, GPU) or not isinstance(dtype, str):
        raise ValueError("Expected a GPU and a dtype name")
    dtype_bytes(dtype)
    _positive(gpu.BW, "BW")
    _positive(gpu.F, "F")
    return gpu


def _root(expr):
    node = parse_index_expr(expr) if isinstance(expr, str) else expr
    if not isinstance(node, IRNode):
        raise ValueError("Expected an expression string or IRNode")
    return inline_lets(node)


def _fresh(used, name):
    while name in used:
        name += "_"
    used.add(name)
    return name


def _base(root, axis, family, branches, states, epi, identity, merge):
    return dict(family=family, axes=sorted(free_indices(root) | bound_axes(root)),
                out_indices=list(order(root)), reduction_axis=axis, branches=branches,
                state_vars=states, identity=identity, merge_rule=merge,
                epilogue_ir=epi.to_dict(), requires_second_pass_read=axis in free_indices(epi))


def _center(root, sums, dims):
    for red in sums:
        body, axis = red.body, red.axis
        if _is(body, Unary, "square"):
            diff = body.arg
        elif (_is(body, Binary, "pow") and body.rhs == Const(2)) or (
                _is(body, Binary, "mul") and _key(body.lhs) == _key(body.rhs)):
            diff = body.lhs
        else:
            continue
        if not _is(diff, Binary, "sub") or not _is(diff.rhs, Binary, "div"):
            continue
        x, mean = diff.lhs, diff.rhs
        denom = mean.rhs
        if (_key(mean.lhs) != _key(Reduce("sum", axis, x)) or axis in bound_axes(x)
                or axis not in free_indices(x)):
            continue
        if not (denom == Reduce("sum", axis, Const(1)) or denom == Const(dims[axis])
                or isinstance(denom, Var) and not denom.indices):
            continue
        used = set(collect_vars(root))
        n, mu, m2 = [_fresh(used, v) for v in ("n", "mu", "m2")]
        replacements: dict[str, IRNode] = {node_hash(red): Var(m2, order(red)),
                        node_hash(mean): Var(mu, order(mean)),
                        node_hash(Reduce("sum", axis, Const(1))): Var(n)}
        for v in _walk(root):
            if _is(v, Binary, "div") and v.rhs == denom and v.lhs == red:
                replacements[node_hash(v)] = Binary("div", Var(m2, order(red)), Var(n))
        epi = substitute(root, replacements)
        if axis in bound_axes(epi):
            continue
        branch = dict(score_ir=x.to_dict(), mask_ir=None, offset_ir=None,
                      count_ir=denom.to_dict(), accumulators=[], epilogue_extra=None)
        return _base(root, axis, _CENTER, [branch], [n, mu, m2], epi, [0, 0, 0],
                     "n=n1+n2; delta=mu2-mu1; mu=mu1+delta*(n2/n); "
                     "m2=m2_1+m2_2+delta*delta*(n1*n2/n); empty states act as identity")
    return None


def _weighted(body):
    factors = list(_terms(body, "mul"))
    for i, term in enumerate(factors):
        if _is(term, Unary, "exp"):
            rest = factors[:i] + factors[i+1:]
            yield term.arg, _fold("mul", rest) if rest else Const(1)


def _gauge(red):
    axis = red.axis
    for arg, weight in _weighted(red.body):
        score, shift, offset = arg, None, None
        if _is(arg, Binary, "sub"):
            candidate = arg.rhs
            peak = candidate
            if _is(candidate, Binary, "max"):
                peak, offset = candidate.lhs, candidate.rhs
                if not _is(peak, Reduce, "max"):
                    peak, offset = offset, peak
            if (_is(peak, Reduce, "max") and peak.axis == axis
                    and _key(peak.body) == _key(arg.lhs)):
                score, shift = arg.lhs, candidate
            else:
                offset = None
        if axis not in free_indices(score) or axis in bound_axes(score) | bound_axes(weight):
            continue
        if offset is not None and axis in free_indices(offset) | bound_axes(offset):
            continue
        return score, shift, offset, weight
    return None


def _initializers(root, red, shift, offset):
    if offset is None:
        return []
    target = _key(Binary("sub", offset, shift))
    matches = []
    for v in _walk(root):
        if not _is(v, Binary, "add"):
            continue
        for lhs, rhs in ((v.lhs, v.rhs), (v.rhs, v.lhs)):
            if lhs == red:
                for arg, coeff in _weighted(rhs):
                    if _key(arg) == target and red.axis not in bound_axes(coeff) | free_indices(coeff):
                        matches.append((v, coeff))
    return list(dict.fromkeys(matches))


def _exponential(root, sums):
    groups = {}
    for red in sums:
        match = _gauge(red)
        if match:
            score, shift, offset, weight = match
            key = (red.axis, _key(score), _key(shift) if shift else None)
            groups.setdefault(key, []).append((red, score, shift, offset, weight))
    for axis in dict.fromkeys(k[0] for k in groups):
        used = set(collect_vars(root))
        states, identity, branches, replacements = [], [], [], {}
        has_log = False
        for (r, digest, _), entries in groups.items():
            if r != axis:
                continue
            _, score, shift, offset, _ = entries[0]
            suffix = str(len(branches)) if branches else ""
            m = _fresh(used, "m" + suffix)
            peak = Var(m, tuple(a for a in order(score) if a != r))
            states.append(m)
            identity.append("-inf")
            mask = score.cond if isinstance(score, Select) else None
            accs, init = [], []
            for red, _, local_shift, _, weight in entries:
                if local_shift:
                    replacements[node_hash(local_shift)] = peak
                initial = _initializers(root, red, local_shift, offset)
                targets = initial or [(red, None)]
                for target, coeff in targets:
                    name = _fresh(used, f"a{len(accs)}" + ("_" + suffix if suffix else ""))
                    states.append(name)
                    identity.append(0)
                    value = Var(name, order(target))
                    accs.append(dict(name=name, value_ir=weight.to_dict(), weight_ir=weight.to_dict(),
                                     indices=list(order(target)), is_scalar=weight == Const(1),
                                     init_ir=coeff.to_dict() if coeff else None))
                    init.append(coeff.to_dict() if coeff else Const(0).to_dict())
                    if shift is None:
                        log = Unary("log", red)
                        if log in set(_walk(root)):
                            replacements[node_hash(log)] = Binary("add", peak, Unary("log", value))
                            has_log = True
                        value = Binary("mul", Unary("exp", peak), value)
                    replacements[node_hash(target)] = value
            branches.append(dict(score_hash=digest, score_ir=score.to_dict(), m_var=m,
                                 shift_ir=shift.to_dict() if shift else None,
                                 mask_ir=mask.to_dict() if mask else None,
                                 offset_ir=offset.to_dict() if offset else None,
                                 init_offset=[offset.to_dict(), init] if offset else None,
                                 accumulators=accs, epilogue_extra=None))
        epi = substitute(root, replacements)
        if axis in bound_axes(epi):
            continue
        if isinstance(epi, Binary) and epi.op in ("add", "sub"):
            for part in (epi.rhs, epi.lhs):
                if not set(states).intersection(collect_vars(part)) and axis not in free_indices(part):
                    branches[0]["epilogue_extra"] = part.to_dict()
                    break
        family = _PRODUCT if len(branches) > 1 else _LOG if has_log else _EXP
        spec = _base(root, axis, family, branches, states, epi, identity,
                     "m_new=max(m1,m2); alpha_i=where(mi > -inf, exp(mi-m_new), 0); "
                     "a_p_new=a_p1*alpha_1+a_p2*alpha_2")
        # A nonzero seed is inserted once, never once per tile.
        spec["initial_state"] = [v for b in branches for v in
                                 ([b["offset_ir"], *b["init_offset"][1]] if b["init_offset"]
                                  else ["-inf"] + [0]*len(b["accumulators"]))]
        return spec
    return None


def _witness(op):
    sigmoid = lambda x: 1 / (1 + math.exp(-x))
    fn = {"sin": math.sin, "cos": math.cos, "tanh": math.tanh, "abs": abs,
          "sqrt": math.sqrt, "relu": lambda x: max(x, 0), "sigmoid": sigmoid,
          "silu": lambda x: x * sigmoid(x),
          "gelu": lambda x: x * math.erfc(-x/math.sqrt(2))/2}[op]
    x, y, c = 0.25, 1.5, 0.75
    left, right = fn(x+c)*fn(y), fn(y+c)*fn(x)
    return dict(op=op, x1=x, x2=y, c=c, lhs=left, rhs=right,
                alpha1=fn(x+c)/fn(x), alpha2=fn(y+c)/fn(y),
                residual=abs(left-right), test="phi(x1+c)*phi(x2) != phi(x2+c)*phi(x1)")


def _prove_exp(z):
    x, y, w, p, q, t = z.Reals("x y w p q t")
    a, b, c = z.Reals("a b c")
    maximum = lambda u, v: z.If(u >= v, u, v)
    solver = z.SolverFor("QF_LRA")
    solver.add(p == maximum(x, y), q == maximum(y, w), t == maximum(p, w))
    solver.push()
    solver.add(t != maximum(x, q))
    peak_ok = solver.check() == z.unsat
    solver.pop()
    solver.add(z.Or(x > p, y > p, y > q, w > q, p > t, q > t, x > t, w > t))
    safe = solver.check() == z.unsat

    exp = z.Function("exp_fn", z.RealSort(), z.RealSort())
    laws = z.SolverFor("QF_UFNRA")
    laws.set(timeout=POLICIES["policy"].exp_proof_timeout_ms)
    laws.add(exp(0) == 1)
    points = (x, y, w, p, q, t)
    # Only paths terminating at the common peak enter a three-way merge.
    for u in points:
        for v in points:
            laws.add(exp(u-v) > 0, exp((u-v)+(v-t)) == exp(u-v)*exp(v-t))

    def pair(i, j, k, l, dest):
        return j*exp(i-dest) + l*exp(k-dest)

    ab, bc = pair(x, a, y, b, p), pair(y, b, w, c, q)
    left, right = pair(p, ab, w, c, t), pair(x, a, q, bc, t)
    direct = a*exp(x-t) + b*exp(y-t) + c*exp(w-t)
    # Ground equalities are sufficient by congruence and distributivity.
    paths = [(x, p), (y, p), (y, q), (w, q)]
    rewrites = [(exp(i-j)*exp(j-t), exp(i-t)) for i, j in paths]
    laws.add(z.Or(*(u != v for u, v in rewrites)))
    path_ok = laws.check() == z.unsat

    def expand(u, v, dest):
        return u*exp(x-dest) + v*exp(y-dest)

    checks = z.SolverFor("QF_UFNRA")
    checks.add(exp(0) == 1)
    normalized_left = a*rewrites[0][1] + b*rewrites[1][1] + c*exp(w-t)
    normalized_right = a*exp(x-t) + b*rewrites[2][1] + c*rewrites[3][1]
    checks.add(z.Or(left != a*rewrites[0][0]+b*rewrites[1][0]+c*exp(w-t),
                    right != a*exp(x-t)+b*rewrites[2][0]+c*rewrites[3][0],
                    normalized_left != direct, normalized_right != direct,
                    normalized_left != normalized_right,
                    ab != expand(a*exp(0), b*exp(0), p)))
    ok = peak_ok and path_ok and checks.check() == z.unsat
    return ok, ok, safe


def _prove_center(z):
    # The raw moments (n, n*u, v+n*u^2) uniquely determine a nonempty
    # centered state. Clear positive denominators before invoking QF_NRA.
    a, b, c, x, y, w, u, v, h = z.Reals("a b c x y w u v h")
    n, d = a+b, y-x
    mean_num = n*x+d*b
    var_num = n*(u+v)+d*d*a*b
    solver = z.SolverFor("QF_NRA")
    solver.set(timeout=POLICIES["policy"].center_proof_timeout_ms)
    solver.add(a > 0, b > 0, c > 0)
    errors = [mean_num-(a*x+b*y),
              var_num+mean_num**2-n*(u+v+a*x*x+b*y*y)]
    # Compare both parenthesizations directly, clearing (a+b)(b+c)(a+b+c).
    k, total = b+c, n+c
    m_bc = k*y+(w-y)*c
    left = k*(total*var_num + total*n*h + c*(n*w-mean_num)**2)
    right = n*(total*(k*(v+h)+(w-y)**2*b*c) + total*k*u + a*(m_bc-k*x)**2)
    errors.extend([left-right, mean_num+c*w-(a*x+m_bc), n+c-(a+k)])
    solver.add(z.Or(n <= 0, k <= 0, total <= 0,
                    *(z.simplify(e, som=True) != 0 for e in errors)))
    ok = solver.check() == z.unsat
    return ok, ok, None


def verify_monoid_z3(monoid_spec: dict[str, Any]) -> dict[str, Any]:
    """Check the canonical family law, independently of floating-point rounding."""
    if not isinstance(monoid_spec, dict):
        raise ValueError("Expected a monoid specification")
    family = monoid_spec.get("family")
    start = perf_counter()
    result: dict[str, bool | str | float | None] = dict(available=False, proved=False, associativity_proved=False,
                  equivalence_proved=False, overflow_safe=None, proof_method=None)
    try:
        import z3
        result["available"] = True
        if family in (_EXP, _LOG, _PRODUCT):
            result["proof_method"] = "Z3 ground exponential identities and QF_LRA maxima"
            assoc, equiv, safe = _prove_exp(z3)
            scope = "finite peaks, one arbitrary component; products follow componentwise"
        elif family == _CENTER:
            result["proof_method"] = "Z3 QF_NRA with positive denominators cleared"
            assoc, equiv, safe = _prove_center(z3)
            scope = "positive counts and real moments; no floating-point overflow claim"
        else:
            raise ValueError("Unsupported merge family")
        proved = assoc and equiv and safe is not False
        result.update(associativity_proved=assoc, equivalence_proved=equiv,
                      overflow_safe=safe, proved=proved,
                      detail=("unsat: " if proved else "inconclusive: ") + scope)
    except (ImportError, ValueError, RuntimeError) as exc:
        result["detail"] = str(exc)
    except Exception as exc:
        if type(exc).__module__.split(".")[0] != "z3":
            raise
        result["detail"] = str(exc)
    result["time_ms"] = (perf_counter()-start)*1000
    return sanitize_json(result)


def _volume(axes, dims):
    return math.prod(dims[a] for a in axes)


def _flops(root, dims):
    return sum(_volume(order(v), dims) * (dims[v.axis] if isinstance(v, Reduce) else 1)
               for v in set(_walk(root)) if isinstance(v, (Binary, Unary, Reduce)))


def _rate(gpu, dtype):
    return (gpu.F_fp32 or gpu.F) if dtype in ("fp32", "float32") else gpu.F


def solve_remat_min_cut(monoid_spec: dict[str, Any], hbm_report: dict[str, Any],
                        dim_sizes: dict[str, int], gpu: str | GPU | None = None, *,
                        dtype: str | None = None) -> dict[str, Any]:
    """Evaluate configured checkpoint boundaries under an ideal bandwidth/compute roofline."""
    gpu, dtype = target_options(gpu, dtype)
    device = _device(gpu, dtype)
    if not all(isinstance(d, dict) for d in (monoid_spec, hbm_report, dim_sizes)):
        raise ValueError("Expected mappings for the specification, traffic and dimensions")
    dims = {a: strict_int(s, str(a), min_val=1) for a, s in dim_sizes.items()}
    axis = monoid_spec.get("reduction_axis")
    if axis not in dims or not monoid_spec.get("branches"):
        raise ValueError("Missing reduction axis or branches")
    from proofline._native import monoids

    policy: MonoidPolicy = POLICIES["policy"]
    branches: list[monoids.Branch] = []
    branch: dict[str, Any]
    for branch in monoid_spec["branches"]:
        score: IRNode = ir_from_dict(branch["score_ir"])
        rows: int = _volume(free_indices(score) - {axis}, dims)
        accumulators: int = sum(_volume(a["indices"], dims) for a in branch["accumulators"])
        branches.append(monoids.Branch(rows, accumulators, _flops(score, dims)))

    # Centered state stores count, mean and moment; other laws have one shift per row.
    row_planes: int = 3 if monoid_spec["family"] == _CENTER else 1
    reduction: monoids.Reduction = monoids.Reduction(
        length=dims[axis],
        input_bytes=_positive(hbm_report.get("input_bytes"), "input_bytes"),
        output_bytes=_positive(hbm_report.get("output_bytes"), "output_bytes"),
        materialized_bytes=sum(t["bytes"] for t in hbm_report.get("materialized_intermediates", [])),
        element_bytes=dtype_bytes(dtype),
        summary_bytes_per_row=row_planes * policy.state_bytes,
        accumulator_bytes=policy.state_bytes,
        work_per_cell=policy.work_per_cell,
        work_per_accumulation=policy.work_per_accumulation,
    )
    boundaries: list[monoids.Boundary] = [
        monoids.Boundary(
            input_moves=b.input_moves, output_moves=b.output_moves,
            intermediate_moves=b.moves if b.save == "intermediates" else 0,
            summary_moves=b.moves if b.save == "summary" else 0,
            work_passes=b.work_passes, replay_passes=b.replay_passes,
        )
        for b in policy.cuts.values()
    ]
    costs: list[monoids.Cut] = monoids.checkpoint_costs(
        reduction, branches, boundaries, _rate(device, dtype), device.BW
    )
    cuts: list[dict[str, Any]] = []
    for (label, boundary), cost in zip(policy.cuts.items(), costs, strict=True):
        saved: list[str] = [] if boundary.save == "none" else [boundary.save, "output"]
        traffic: float = cost.traffic
        cuts.append(dict(name=label, save_set=label, saved_tensors=saved,
                         hbm_bytes_fwd_plus_bwd=int(traffic) if traffic % 1 == 0 else traffic,
                         recompute_flops=int(cost.replay_work), t_mem_us=cost.memory_seconds * 1e6,
                         t_comp_us=cost.compute_seconds * 1e6, total_cost_us=cost.seconds * 1e6))
    reference: dict[str, Any] = next(c for c in cuts if c["name"] == "intermediates_full")
    best: dict[str, Any] = min(cuts, key=lambda c: c["total_cost_us"])
    return sanitize_json(dict(recommended_save_set=best["name"], saved_tensors=best["saved_tensors"],
                              cuts=cuts, hbm_saved_vs_full_x=reference["hbm_bytes_fwd_plus_bwd"] /
                              best["hbm_bytes_fwd_plus_bwd"],
                              cost_speedup_vs_full_x=reference["total_cost_us"]/best["total_cost_us"]))


def _sample(torch, root, dims, axis, scale, seed, spec=None):
    policy: MonoidPolicy = POLICIES["policy"]
    small = {a: min(policy.sample_extent, s) for a, s in dims.items()}
    if small[axis] % policy.sample_tile == 0 and small[axis] > policy.sample_tile:
        small[axis] -= 1
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shapes, integers = {}, set()
    for node in _walk(root):
        if isinstance(node, Var):
            shapes[node.name] = tuple(small[a] for a in node.indices)
        elif isinstance(node, Gather):
            shape = [small[a] for a in node.indices]
            shape.insert(node.axis, small[axis])
            shapes.setdefault(node.name, tuple(shape))
            integers.update(collect_vars(node.gather_idx))
    inputs = {}
    for name, shape in shapes.items():
        if name in integers:
            tensor = torch.randint(small[axis], shape, generator=generator, device="cpu")
        else:
            tensor = torch.randn(shape, generator=generator, device="cpu",
                                 dtype=torch.float32)*scale if shape else torch.tensor(scale, dtype=torch.float32)
        inputs[name] = tensor
    if spec and spec["family"] == _CENTER:
        count = ir_from_dict(spec["branches"][0]["count_ir"])
        if isinstance(count, Var):
            inputs[count.name] = torch.tensor(float(small[axis]))
        elif isinstance(count, Const):
            # Resize only count denominators when shrinking an axis.
            def resize(v):
                changes = {k: resize(child) for k, child in vars(v).items()
                           if isinstance(child, IRNode)}
                if (_is(v, Binary, "div") and v.rhs == count
                        and _is(v.lhs, Reduce, "sum") and v.lhs.axis == axis):
                    changes["rhs"] = Const(small[axis])
                return replace(v, **changes) if changes else v
            root = resize(root)
    return root, small, inputs


def _align(tensor, src, dst):
    if tuple(src) == tuple(dst):
        return tensor
    return tensor.permute([src.index(a) for a in dst if a in src]).reshape(
        tuple(tensor.shape[src.index(a)] if a in src else 1 for a in dst))


def _metrics(torch, actual, expected):
    delta = (actual.double()-expected.double()).abs()
    rms = delta.square().mean().sqrt()/expected.double().square().mean().sqrt().clamp_min(1e-30)
    maximum = delta.max().item()
    relative = rms.item()
    if not math.isfinite(maximum) or not math.isfinite(relative):
        raise ArithmeticError("Non-finite sampled output")
    return maximum, relative, bool((delta <= POLICIES["policy"].parity_tolerance*expected.abs().clamp_min(1)).all())


def _tile_eval(node, axis, start, length, inputs, dims):
    # Preserve absolute index coordinates for comparisons in partial tiles.
    tile = dict(inputs)
    for v in _walk(node):
        if isinstance(v, Var) and axis in v.indices:
            tile[v.name] = inputs[v.name][tuple(slice(start, start+length) if a == axis
                                               else slice(None) for a in v.indices)]
        if isinstance(v, Gather) and axis in v.indices:
            indices: list[str | None] = list(v.indices)
            indices.insert(v.axis, None)
            tile[v.name] = inputs[v.name][tuple(slice(start, start+length) if a == axis
                                               else slice(None) for a in indices)]
    if start:
        index = IndexVar(axis)
        node = substitute(node, {node_hash(index): Binary("add", index, Const(start))})
    return eval_loop_ir_cpu(node, tile, {**dims, axis: length})


def _centered_state(
    score: IRNode,
    axis: str,
    inputs: dict[str, Tensor],
    dims: dict[str, int],
    block: int,
) -> tuple[Tensor, Tensor, Tensor]:
    import torch

    rows: tuple[str, ...] = tuple(a for a in order(score) if a != axis)
    shape: tuple[int, ...] = tuple(dims[a] for a in rows)
    count: int = 0
    mean: Tensor = torch.zeros(shape)
    moment: Tensor = torch.zeros(shape)
    start: int
    for start in range(0, dims[axis], block):
        length: int = min(block, dims[axis] - start)
        tile: Tensor = _tile_eval(score, axis, start, length, inputs, dims)
        values: Tensor = _align(tile, order(score), rows + (axis,))
        local: Tensor = values.mean(-1)
        delta: Tensor = local - mean
        moment += (values - local.unsqueeze(-1)).square().sum(-1) + delta.square() * (
            count * length / (count + length)
        )
        count += length
        mean += delta * (length / count)
    return torch.tensor(float(count)), mean, moment


def _stream(
    torch: ModuleType, spec: dict[str, Any], inputs: dict[str, Tensor], dims: dict[str, int], block: int,
) -> Tensor:
    env: dict[str, Tensor] = dict(inputs)
    if spec["family"] == _CENTER:
        score: IRNode = ir_from_dict(spec["branches"][0]["score_ir"])
        state: tuple[Tensor, Tensor, Tensor] = _centered_state(score, spec["reduction_axis"], inputs, dims, block)
        env.update(zip(spec["state_vars"], state, strict=True))
    else:
        _merge_branches(torch, spec, inputs, dims, block, env)
    epi: IRNode = ir_from_dict(spec["epilogue_ir"])
    return _align(eval_loop_ir_cpu(epi, env, dims), order(epi), spec["out_indices"])


def _merge_branches(
    torch: ModuleType, spec: dict[str, Any], inputs: dict[str, Tensor], dims: dict[str, int],
    block: int, env: dict[str, Tensor],
) -> None:
    axis = spec["reduction_axis"]
    branches = spec["branches"]
    for branch in branches:
        score = ir_from_dict(branch["score_ir"])
        rows = tuple(a for a in order(score) if a != axis)
        shape = tuple(dims[a] for a in rows)
        m = torch.full(shape, -math.inf)
        if branch["offset_ir"]:
            offset = ir_from_dict(branch["offset_ir"])
            m = _align(eval_loop_ir_cpu(offset, inputs, dims), order(offset), rows).expand(shape)
        env[branch["m_var"]] = m
        for acc in branch["accumulators"]:
            axes = acc["indices"]
            value = torch.zeros(tuple(dims[a] for a in axes))
            if acc["init_ir"]:
                coeff = ir_from_dict(acc["init_ir"])
                value += _align(eval_loop_ir_cpu(coeff, inputs, dims), order(coeff), axes)
            env[acc["name"]] = value

    for start in range(0, dims[axis], block):
        length = min(block, dims[axis]-start)
        for branch in branches:
            score = ir_from_dict(branch["score_ir"])
            rows = tuple(a for a in order(score) if a != axis)
            s = _align(_tile_eval(score, axis, start, length, inputs, dims), order(score), rows+(axis,))
            old = env[branch["m_var"]]
            peak = s.amax(-1)
            new = torch.maximum(old, peak)
            env[branch["m_var"]] = new
            probs = torch.where(peak.unsqueeze(-1) > -math.inf, (s-peak.unsqueeze(-1)).exp(), 0.)
            first = torch.where(old > -math.inf, (old-new).exp(), 0.)
            second = torch.where(peak > -math.inf, (peak-new).exp(), 0.)
            for acc in branch["accumulators"]:
                name, axes = acc["name"], tuple(acc["indices"])
                weight = ir_from_dict(acc["value_ir"])
                values = _tile_eval(weight, axis, start, length, inputs, dims)
                dest = axes+(axis,)
                partial = (_align(probs, rows+(axis,), dest)*_align(values, order(weight), dest)).sum(-1)
                env[name] = env[name]*_align(first, rows, axes) + partial*_align(second, rows, axes)


def _verify_cpu(root, spec, dims, scale, seed):
    tile: int = POLICIES["policy"].sample_tile
    result: dict[str, bool | str | float | None] = dict(verified=False, max_abs_diff=None, rms_rel_err=None, tile_size=tile, n_tiles=0)
    try:
        import torch
        axis = spec["reduction_axis"]
        root, small, inputs = _sample(torch, root, dims, axis, scale, seed, spec)
        result["n_tiles"] = (small[axis]+tile-1)//tile
        reference = eval_loop_ir_cpu(root, inputs, small)
        actual = _stream(torch, spec, inputs, small, tile)
        maximum, relative, ok = _metrics(torch, actual, reference)
        result.update(verified=ok, max_abs_diff=maximum, rms_rel_err=relative)
    except (ImportError, ArithmeticError, RuntimeError, ValueError) as exc:
        result["detail"] = str(exc)
    return result


def _kernel(root, axis):
    for red in _walk(root):
        if not _is(red, Reduce, "sum") or red.axis != axis:
            continue
        factors = list(_terms(red.body, "mul"))
        for i, phi in enumerate(factors):
            if (isinstance(phi, Unary) and phi.op in NONLINEAR_OPS | {"exp"}
                    and axis in free_indices(phi)):
                rest = factors[:i] + factors[i+1:]
                return red, phi, _fold("mul", rest) if rest else Const(1)
    return None


def _features(torch, red, phi, value, row, inputs, small, dims):
    """Contract polynomial tensor powers before the outer product, when separable."""
    score, axis = phi.arg, red.axis
    if not _is(score, Reduce, "sum") or not _is(score.body, Binary, "mul"):
        return
    k = score.axis
    x, y = score.body.lhs, score.body.rhs
    if axis in free_indices(x):
        x, y = y, x
    if (free_indices(x) != {row, k} or free_indices(y) != {axis, k}
            or row in free_indices(value) or axis not in free_indices(value)):
        return
    cols = tuple(a for a in order(value) if a != axis)

    def load(v, axes):
        return _align(eval_loop_ir_cpu(v, inputs, small), order(v), axes)

    a, b = load(x, (row, k)), load(y, (axis, k))
    weights = load(value, (axis,)+cols).flatten(1) if cols else load(value, (axis,))[:, None]
    fa, fb = torch.ones_like(a[:, :1]), torch.ones_like(b[:, :1])
    coefs: tuple[float, ...] = POLICIES["policy"].polynomials[phi.op]
    result = coefs[0]*(fa @ (fb.T @ weights))
    width = 1
    for degree in range(1, len(coefs)):
        fa = (fa.unsqueeze(-1)*a[:, None, :]).flatten(1)
        fb = (fb.unsqueeze(-1)*b[:, None, :]).flatten(1)
        if coefs[degree]:
            result = result + coefs[degree]*(fa @ (fb.T @ weights))
            width += dims[k]**degree
        out = result.reshape((small[row],)+tuple(small[c] for c in cols))
        yield degree, _align(out, (row,)+cols, order(red)), width*_volume(cols, dims)


def _approx_cpu(torch, root, axis, dims, device, dtype, scale, seed):
    root, small, inputs = _sample(torch, root, dims, axis, scale, seed)
    reference = eval_loop_ir_cpu(root, inputs, small)
    candidates = []
    baseline = max(1, _flops(root, dims))
    rate = _rate(device, dtype)
    used = set(inputs)
    name = _fresh(used, "_candidate")

    def record(kind, flops, target=None, value=None, **params):
        expr, env = root, inputs
        if target is not None:
            expr = substitute(root, {node_hash(target): Var(name, order(target))})
            env = {**inputs, name: value}
        else:
            env = value
        error = None
        try:
            actual = eval_loop_ir_cpu(expr, env, small)
            _, error, _ = _metrics(torch, actual, reference)
        except (ArithmeticError, RuntimeError, ValueError):
            pass
        candidates.append(dict(kind=kind, method=kind, measured_rms_rel_err=error,
                               estimated_time_us=1e6*flops/rate, estimated_flops=flops, **params))

    policy: MonoidPolicy = POLICIES["policy"]
    match = _kernel(root, axis)
    if match:
        red, phi, weight = match
        matrix = eval_loop_ir_cpu(phi, inputs, small)
        other = [a for a in order(phi) if a != axis]
        row = other[-1] if other else None
        if phi.op in policy.polynomials:
            features = list(_features(torch, red, phi, weight, row, inputs, small, dims)) if row else []
            if features:
                residual = max(0, baseline-_flops(red, dims))
                for p, out, width in features:
                    record("polynomial_feature_map", residual+2*(dims[row]+dims[axis])*width,
                           red, out, degree=p)
            else:
                # Nonseparable scores still allow Taylor evaluation, with no
                # assumption that the full score matrix can be eliminated.
                arg = eval_loop_ir_cpu(phi.arg, inputs, small)
                coefs: tuple[float, ...] = policy.polynomials[phi.op]
                out = torch.full_like(arg, coefs[0])
                for p in range(1, len(coefs)):
                    out = out + coefs[p]*arg.pow(p)
                    record("taylor", baseline+2*p*_volume(order(phi), dims), phi, out, degree=p)
        if row:
            axes = tuple(other)+(axis,)
            mat = _align(matrix, order(phi), axes)
            m, n = mat.shape[-2:]
            if torch.isfinite(mat).all():
                u, s, vh = torch.linalg.svd(mat, full_matrices=False)
                for frac in policy.rank_fractions:
                    rank = max(1, math.ceil(frac*min(m, n)))
                    out = (u[..., :rank]*s[..., None, :rank]) @ vh[..., :rank, :]
                    # Include a dense factorization cost for a changing matrix.
                    cells = _volume(axes, dims)
                    cost = baseline + cells*min(dims[row], dims[axis])*(
                        policy.factorization_work + policy.projection_work*frac
                    )
                    record("truncated_svd", cost, phi, _align(out, axes, order(phi)),
                           rank=rank, r_frac=frac)
            distance = ((torch.arange(m)[:, None]+0.5)/m-(torch.arange(n)+0.5)/n).abs()
            for frac in policy.window_fractions:
                out = torch.where(distance <= frac/2, mat, 0.)
                cost = baseline - (1-frac)*min(baseline, _flops(red, dims))
                record("local_window", cost, phi, _align(out, axes, order(phi)), window_frac=frac)
    # Local rounding probes measure the complete expression, independently
    # of the generic operator report returned as additional context.
    for precision in policy.precision_probes:
        dt: Any = torch.bfloat16 if precision == "bf16" else torch.float16
        rounded: dict[str, Any] = {k: v.to(dt).float() if v.is_floating_point() else v for k, v in inputs.items()}
        record("precision", baseline*rate/_rate(device, precision), value=rounded, dtype=precision)
    return candidates, small


def discover_approximate_fallback(ir, reduction_axis, dim_sizes, gpu=None, *,
                                  dtype=None, max_rel_error=Default.CONFIGURED, input_scale=None,
                                  seed=Default.CONFIGURED) -> dict[str, Any]:
    """Sample end-to-end errors. Rank by estimated compute time, not CPU timing."""
    if max_rel_error is Default.CONFIGURED:
        max_rel_error = POLICIES["policy"].max_rel_error
    gpu, dtype = target_options(gpu, dtype)
    if input_scale is None:
        input_scale = settings("discover")["input_scale"]
    root, device = _root(ir), _device(gpu, dtype)
    find_hbm_bottleneck_tensors(root, dim_sizes, device, dtype=dtype)
    if not isinstance(reduction_axis, str) or reduction_axis not in bound_axes(root):
        raise ValueError("Expected a bound reduction axis")
    scale = _positive(input_scale, "input_scale")
    seed = seed_value(seed)
    tol = None if max_rel_error is None else _positive(max_rel_error, "max_rel_error")
    bridge, candidates, small, notes = None, [], {}, []
    try:
        from proofline.discovery.accuracy_pareto import analyze_operator_pareto
        bridge = analyze_operator_pareto("gemm", device, max_rel_error=tol)
    except (ImportError, ValueError, TypeError, RuntimeError) as exc:
        notes.append(str(exc))
    try:
        import torch
        candidates, small = _approx_cpu(torch, root, reduction_axis, dim_sizes, device,
                                        dtype, scale, seed)
    except (ImportError, RuntimeError, ValueError, ArithmeticError) as exc:
        notes.append(str(exc))
    feasible = [c for c in candidates if tol is None or
                (c["measured_rms_rel_err"] is not None and c["measured_rms_rel_err"] <= tol)]
    return sanitize_json(dict(kind="approximate_discovery", reduction_axis=reduction_axis,
                              max_rel_error=tol, candidates=candidates, feasible=feasible,
                              recommended=min(feasible, key=lambda c: c["estimated_time_us"], default=None),
                              sample_dims=small, precision_bridge=bridge, notes=notes))


def discover_online_algorithm(expr_or_ir, dim_sizes, gpu=None, *, dtype=None,
                              max_rel_error=None, input_scale=None, verify_z3=Default.CONFIGURED,
                              verify_cpu=Default.CONFIGURED, seed=Default.CONFIGURED) -> dict[str, Any]:
    """Discover a structural reduction law and report its validation separately."""
    gpu, dtype = target_options(gpu, dtype)
    if input_scale is None:
        input_scale = settings("discover")["input_scale"]
    root, device = _root(expr_or_ir), _device(gpu, dtype)
    scale = _positive(input_scale, "input_scale")
    seed = seed_value(seed)
    verify_z3 = flag_value(verify_z3, "verify_z3")
    verify_cpu = flag_value(verify_cpu, "verify_cpu")
    tol = None if max_rel_error is None else _positive(max_rel_error, "max_rel_error")
    hbm = find_hbm_bottleneck_tensors(root, dim_sizes, device, dtype=dtype)
    sums = list(dict.fromkeys(v for v in _walk(root) if _is(v, Reduce, "sum")))
    spec = _center(root, sums, dim_sizes) or _exponential(root, sums)
    axis = spec["reduction_axis"] if spec else next((v.axis for v in _walk(root)
                                                     if isinstance(v, Reduce)), None)
    reason = witness = proof = cut = stability = parity = approx = None
    naive = hbm["naive_hbm_bytes"]
    streamed = naive
    if spec:
        from proofline.evidence._fp_bounds import infer_fp_error_bound
        # The shared-node analysis omits single-consumer reduction outputs.
        # An unfused producer still writes them once and the next stage reads
        # them once. Count each distinct producer only once.
        seen = {item["hash"] for item in hbm["materialized_intermediates"]}
        extra = 0
        for branch in spec["branches"]:
            score = ir_from_dict(branch["score_ir"])
            if bound_axes(score) and node_hash(score) not in seen:
                extra += 2*dtype_bytes(dtype)*_volume(order(score), dim_sizes)
                seen.add(node_hash(score))
        naive += extra
        hbm["unfused_producer_traffic_bytes"] = extra
        hbm["naive_hbm_bytes"] = naive
        hbm["hbm_gap_x"] = naive/hbm["ideal_streamed_hbm_bytes"]
        streamed = hbm["ideal_streamed_hbm_bytes"]
        if spec["requires_second_pass_read"]:
            streamed += hbm["input_bytes"]
        proof = verify_monoid_z3(spec) if verify_z3 else None
        parity = _verify_cpu(root, spec, dim_sizes, scale, seed) if verify_cpu else None
        cut = solve_remat_min_cut(spec, hbm, dim_sizes, device, dtype=dtype)
        stability = infer_fp_error_bound("reduction" if spec["family"] == _CENTER else "lse_reduce",
                                         dtype=dtype, reduction_len=dim_sizes[axis], input_bound=scale)
    else:
        reason = "NO_SUPPORTED_REDUCTION_LAW"
        for red in sums:
            match = next((v for v in _walk(red.body) if isinstance(v, Unary)
                          and v.op in NONLINEAR_OPS and bound_axes(v.arg)
                          and red.axis in free_indices(v.arg)), None)
            if match:
                axis = red.axis
                reason = f"NON_HOMOMORPHIC_KERNEL_INSIDE_REDUCTION:{match.op}"
                witness = _witness(match.op)
                break
    if axis and (not spec or tol is not None):
        approx = discover_approximate_fallback(root, axis, dim_sizes, device, dtype=dtype,
                                               max_rel_error=tol if tol is not None else POLICIES["policy"].max_rel_error,
                                               input_scale=scale, seed=seed)
    return sanitize_json(dict(
        kind="monoid_discovery", device=device.name, arch=device.arch, dtype=dtype,
        expr=expr_or_ir if isinstance(expr_or_ir, str) else format_ir(expr_or_ir),
        exact_monoid_found=bool(spec), monoid_family=spec["family"] if spec else None,
        reduction_axis=axis, state_tuple=spec["state_vars"] if spec else [],
        merge_rule=spec["merge_rule"] if spec else None,
        epilogue_expr=format_ir(ir_from_dict(spec["epilogue_ir"])) if spec else None,
        monoid_spec=spec, hbm_report=hbm, naive_hbm_bytes=naive,
        streamed_hbm_bytes=streamed, hbm_reduction_x=naive/streamed,
        falsification_reason=reason, falsification_witness=witness, z3_proof=proof,
        remat_min_cut=cut, fp_stability=stability, cpu_parity=parity,
        approximate_discovery=approx))


def format_monoid_report(report: dict[str, Any]) -> str:
    """Render a compact summary without equating estimates with measurements."""
    lines = [f"Monoid discovery | {report['device']} ({report['arch']}) | {report['dtype']}",
             f"Reduction axis: {report['reduction_axis']}"]
    if report["exact_monoid_found"]:
        lines.extend([f"Family: {report['monoid_family']}",
                      f"State: ({', '.join(report['state_tuple'])})",
                      f"Merge: {report['merge_rule']}", f"Epilogue: {report['epilogue_expr']}",
                      f"Backward save set: {report['remat_min_cut']['recommended_save_set']}"])
    else:
        lines.append(f"No exact match: {report['falsification_reason']}")
    lines.append(f"Estimated HBM: {report['naive_hbm_bytes']} -> "
                 f"{report['streamed_hbm_bytes']} bytes ({report['hbm_reduction_x']:.2f}x)")
    for label, key, flag in (("Z3", "z3_proof", "proved"), ("CPU", "cpu_parity", "verified")):
        check = report.get(key)
        lines.append(f"{label}: " + ("skipped" if not check else "passed" if check[flag] else "unverified"))
    if report.get("approximate_discovery"):
        best = report["approximate_discovery"]["recommended"]
        lines.append("Approximation: " + (best["kind"] if best else "none feasible"))
    return "\n".join(lines)
