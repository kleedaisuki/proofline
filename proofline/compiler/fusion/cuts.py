"""Fusion planning: cuts."""
from __future__ import annotations

import hashlib
import math
from typing import Any

from proofline.compiler.fusion.adjoints import _node_primary_out_bytes
from proofline.compiler.fusion.contracts import _fmt_shape
from proofline.compiler.fusion.passes import (
    Boundary,
    ForwardPlan,
    ForwardProblem,
    Partition,
)
from proofline.compiler.fusion.policy import fits_l2


def connect_forward(
    problem: ForwardProblem,
    partition: Partition,
    forward: ForwardPlan,
) -> Boundary:

    # 5. Build eval_cached_subgraphs with exact cache footprint, per-step read bytes, tensor versions & captured scalars
    eval_cached: list[dict[str, Any]] = []
    if partition.eval_inv_ids:
        inv_nodes = [problem.by_id[i] for i in sorted(partition.eval_inv_ids)]
        consumed_inv_ids = {pid for pid, _ in forward.cache_consumer_edges}
        escaped_inv_ids = sorted(consumed_inv_ids | (partition.eval_inv_ids & problem.output_node_ids))
        if not escaped_inv_ids:
            escaped_inv_ids = [inv_nodes[-1].id]
        cache_footprint_b = float(sum(float(problem.by_id[i].attrs.get("out_bytes", 0.0)) for i in escaped_inv_ids))
        raw_hoisted_hbm_b = float(sum(n.Q_fwd for n in inv_nodes))

        m_src_ver = getattr(problem.model, "_orig_mod", problem.model)
        ver_parts = [f"p{idx}:v{int(getattr(p, '_version', 0))}" for idx, p in enumerate(m_src_ver.parameters())]
        ver_parts.extend(f"b{idx}:v{int(getattr(b, '_version', 0))}" for idx, b in enumerate(m_src_ver.buffers()))
        ver_sig = hashlib.blake2b(",".join(ver_parts).encode("utf-8"), digest_size=4).hexdigest() if ver_parts else "0"

        def _encode_scalar_exact(v: Any) -> str:
            if isinstance(v, bool):
                return f"bool:{v}"
            if isinstance(v, int):
                return f"int:{v}"
            if isinstance(v, float):
                if math.isnan(v):
                    return "float:nan"
                return f"float:{v.hex()}"
            return f"{type(v).__name__}:{repr(v)}"

        captured_scalars: list[str] = []
        for nd_inv in inv_nodes:
            s_args = nd_inv.attrs.get("scalar_args")
            if s_args:
                vals = ",".join(_encode_scalar_exact(v) for v in s_args)
                captured_scalars.append(f"{nd_inv.name}#{nd_inv.id}=({vals})")
        scalar_sig = (
            hashlib.blake2b("|".join(captured_scalars).encode("utf-8"), digest_size=8).hexdigest()
            if captured_scalars
            else "none"
        )
        cached_shapes_str = ",".join(_fmt_shape(problem.by_id[i].attrs.get("out_shape")) for i in escaped_inv_ids)
        inv_key = f"weight/tensor_ver={ver_sig}/shape={cached_shapes_str}/dtype={problem.dtype}/scalars_hash={scalar_sig}"

        eval_cached.append(
            {
                "op_ids": [n.id for n in inv_nodes],
                "op_names": [n.name for n in inv_nodes],
                "cached_tensor_ids": [f"t{i}" for i in escaped_inv_ids],
                "cache_footprint_bytes": int(cache_footprint_b),
                "cache_footprint_MB": round(cache_footprint_b / 1e6, 4),
                "per_step_read_bytes": int(forward.cache_read_bytes_total),
                "per_step_read_MB": round(forward.cache_read_bytes_total / 1e6, 4),
                "captured_scalars": captured_scalars,
                "scalar_digest": scalar_sig,
                "tensor_version_sig": ver_sig,
                "invalidation_key": inv_key,
                "saved_GFLOP": round(sum(n.W_fwd for n in inv_nodes) / 1e9, 4),
                "saved_HBM_MB": round(max(0.0, raw_hoisted_hbm_b - forward.cache_read_bytes_total) / 1e6, 4),
                "raw_hoisted_HBM_MB": round(raw_hoisted_hbm_b / 1e6, 4),
                "action": "Precompute once at model.eval() / weight-load (invalidate on weight/tensor_version/shape/dtype/scalar change); consumers read cached buffer each step.",
            }
        )

    # 6. Record ALL inter-kernel cut edges keyed by (src_k, dst_k, pid) so parallel crossing tensors are never dropped!
    cut_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, int, int]] = set()
    for nd in partition.active_nodes:
        dst_k = forward.node_to_in_kidx.get(nd.id)
        dst_g = forward.node_to_gidx.get(nd.id)
        if dst_k is None:
            continue
        for pid in nd.parents:
            if pid in partition.eval_inv_ids:
                continue
            if forward.node_to_gidx.get(pid) == dst_g:
                continue
            src_k = forward.node_to_out_kidx.get(pid)
            if src_k is not None and src_k != dst_k and (src_k, dst_k, pid) not in seen_edges:
                assert src_k < dst_k, f"Non-topological kernel edge K{src_k + 1} -> K{dst_k + 1}"
                seen_edges.add((src_k, dst_k, pid))
                pnd = problem.by_id[pid]
                ob = _node_primary_out_bytes(pnd)
                l2_fit = fits_l2(ob, problem.l2_b)
                cut_edges.append(
                    {
                        "src_kernel": f"K{src_k + 1}",
                        "dst_kernel": f"K{dst_k + 1}",
                        "tensor_id": f"t{pid}",
                        "shape": list(pnd.attrs.get("out_shape", ())),
                        "bytes": int(round(ob)),
                        "bytes_MB": round(ob / 1e6, 4),
                        "l2_resident": l2_fit,
                        "l2_note": "single-tensor capacity estimate (<=50% L2)" if l2_fit else "exceeds 50% L2 estimate",
                        "is_skip_bypass": bool(dst_k - src_k > 1),
                    }
                )
    cut_edges.extend(forward.extra_internal_cut_edges)

    return Boundary(
        cut_edges=cut_edges,
        eval_cached=eval_cached,
    )
