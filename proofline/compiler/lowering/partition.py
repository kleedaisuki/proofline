"""Partition for fx_triton_codegen."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from proofline.compiler.lowering.patterns import (
    _broadcast_kind,
    _classify_gemm_node,
    _classify_native_reduction_node,
    _classify_pointwise_node,
    _is_view_or_meta_node,
    _match_decomposed_rmsnorm_cores,
    _node_tensor_meta,
)

if TYPE_CHECKING:
    from torch.fx import Node


def _node_fx_inputs(node: Node) -> list[Node]:
    import torch.fx as fx

    deps: list[Node] = []
    seen: set[Node] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, fx.Node):
            if obj not in seen:
                seen.add(obj)
                deps.append(obj)
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                _walk(item)

    _walk(node.args)
    _walk(node.kwargs)
    return deps


def _would_create_cycle(
    candidate_group_nodes: set[Any],
    existing_groups: Sequence[set[Any]],
    node_to_group_idx: Mapping[Any, int],
) -> bool:
    """Exact cycle test on the contracted graph when `candidate_group_nodes` is contracted into one super-node."""
    # Map every node to a super-node id: -1 for candidate_group_nodes, existing group id, or singleton node id
    def _sid(n: Any) -> Any:
        if n in candidate_group_nodes:
            return ("CAND",)
        gi = node_to_group_idx.get(n)
        if gi is not None:
            return ("G", gi)
        return ("N", n.name)

    # Collect member nodes for every existing group touched during BFS
    def _members(sid: Any) -> set[Any]:
        tag = sid[0]
        if tag == "CAND":
            return candidate_group_nodes
        if tag == "G":
            return existing_groups[sid[1]]
        return set()

    # Forward BFS starting from all external successors of `candidate_group_nodes`
    queue: deque[Any] = deque()
    visited: set[Any] = set()
    for n in candidate_group_nodes:
        for u in n.users:
            if u in candidate_group_nodes:
                continue
            su = _sid(u)
            if su not in visited:
                visited.add(su)
                queue.append((su, u))

    while queue:
        sid, rep_node = queue.popleft()
        members = _members(sid) if sid[0] != "N" else {rep_node}
        for m in members:
            for u in m.users:
                su = _sid(u)
                if su == ("CAND",):
                    return True
                if su not in visited:
                    visited.add(su)
                    queue.append((su, u))
    return False


def _extract_epilogue_chain(
    tail_node: Any,
    target_shape: tuple[int, ...],
    group_nodes: set[Any],
    claimed: set[Any],
    existing_groups: Sequence[set[Any]],
    node_to_group_idx: Mapping[Any, int],
    modules: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], Any]:
    """Greedily absorb a cycle-free linear chain of fusible pointwise epilogue ops after `tail_node`."""
    import torch.fx as fx

    epilogue_steps: list[dict[str, Any]] = []
    cur = tail_node
    while len(cur.users) == 1:
        u = next(iter(cur.users))
        if u in claimed or u in group_nodes or u.op in ("output", "placeholder", "get_attr"):
            break
        pw = _classify_pointwise_node(u, modules)
        if pw is None:
            break
        u_shape, _ = _node_tensor_meta(u)
        if u_shape != target_shape:
            break

        # Validate external operand shapes for binary ops
        ext_node: Any = None
        ext_bcast: str | None = None
        cur_side = "only"
        scalar_val: float | None = None
        if pw["kind"] == "binary":
            lhs, rhs = pw["lhs"], pw["rhs"]
            if lhs is cur and rhs is cur:
                cur_side = "both"
            elif lhs is cur:
                cur_side = "lhs"
                if isinstance(rhs, fx.Node):
                    ext_node = rhs
                else:
                    scalar_val = float(rhs)
            elif rhs is cur:
                cur_side = "rhs"
                if isinstance(lhs, fx.Node):
                    ext_node = lhs
                else:
                    scalar_val = float(lhs)
            else:
                break
            if ext_node is not None:
                ext_shape, _ = _node_tensor_meta(ext_node)
                if ext_shape is None:
                    break
                ext_bcast = _broadcast_kind(ext_shape, target_shape)
                if ext_bcast is None:
                    break
        elif pw["x"] is not cur:
            break

        trial = group_nodes | {u}
        if _would_create_cycle(trial, existing_groups, node_to_group_idx):
            break

        group_nodes.add(u)
        epilogue_steps.append(
            {
                "node": u,
                "desc": pw,
                "cur_side": cur_side,
                "ext_node": ext_node,
                "ext_bcast": ext_bcast,
                "scalar_val": scalar_val,
            }
        )
        cur = u
    return epilogue_steps, cur


def _partition_fx_graph(gm: Any) -> list[dict[str, Any]]:
    """Partition an FX GraphModule into topologically sorted acyclic lowered groups."""
    import torch.fx as fx

    modules = dict(gm.named_modules())
    all_nodes = list(gm.graph.nodes)
    topo_idx = {n: i for i, n in enumerate(all_nodes)}

    compute_nodes = [n for n in all_nodes if n.op not in ("placeholder", "get_attr", "output")]
    claimed: set[Any] = set()
    groups: list[dict[str, Any]] = []
    group_sets: list[set[Any]] = []
    node_to_gidx: dict[Any, int] = {}

    def _register_group(gdict: dict[str, Any], gnodes: set[Any]) -> int:
        gidx = len(groups)
        gdict["node_set"] = gnodes
        gdict["nodes"] = sorted(gnodes, key=lambda x: topo_idx[x])
        groups.append(gdict)
        group_sets.append(gnodes)
        for n in gnodes:
            claimed.add(n)
            node_to_gidx[n] = gidx
        return gidx

    # Pass 1: Pre-identify decomposed RMSNorm cores (reserve internal nodes so GEMM/pointwise don't tear them apart)
    decomposed_rms = _match_decomposed_rmsnorm_cores(compute_nodes)
    rms_reserved: set[Any] = set()
    for info in decomposed_rms:
        rms_reserved.update(info["core_nodes"])

    # Pass 2: `fused_gemm_epilogue`
    for node in compute_nodes:
        if node in claimed or node in rms_reserved:
            continue
        ginfo = _classify_gemm_node(node, modules)
        if ginfo is None:
            continue
        gnodes: set[Any] = {node}
        ep_steps, out_node = _extract_epilogue_chain(
            node,
            ginfo["out_shape"],
            gnodes,
            claimed | rms_reserved,
            group_sets,
            node_to_gidx,
            modules,
        )
        mod_names = [ginfo["module_name"]] if ginfo["module_name"] else []
        for st in ep_steps:
            mn = st["desc"].get("module_name")
            if mn:
                mod_names.append(mn)
        _register_group(
            {
                "pattern": "fused_gemm_epilogue",
                "gemm": ginfo,
                "epilogue": ep_steps,
                "out_node": out_node,
                "out_nodes": [out_node],
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 3: `fused_rowwise_reduction` (both native LayerNorm/RMSNorm/Softmax and decomposed RMSNorm)
    red_candidates: list[dict[str, Any]] = []
    decomp_by_out = {info["out_node"]: info for info in decomposed_rms}
    for node in compute_nodes:
        if node in claimed:
            continue
        if node in decomp_by_out:
            red_candidates.append(decomp_by_out[node])
            continue
        if node in rms_reserved:
            continue
        rinfo = _classify_native_reduction_node(node, modules)
        if rinfo is not None:
            red_candidates.append(rinfo)

    for rinfo in red_candidates:
        core_set = set(rinfo["core_nodes"])
        if any(n in claimed for n in core_set):
            continue
        gnodes = set(core_set)

        # Optional preceding residual add `h = a + b`
        x_node = rinfo["x_node"]
        res_add_node = None
        res_lhs = None
        res_rhs = None
        save_residual = False
        if (
            isinstance(x_node, fx.Node)
            and x_node not in claimed
            and x_node not in rms_reserved
            and x_node.op not in ("placeholder", "get_attr", "output")
        ):
            pw_prev = _classify_pointwise_node(x_node, modules)
            if (
                pw_prev is not None
                and pw_prev["op"] == "add"
                and abs(float(pw_prev.get("alpha", 1.0)) - 1.0) < 1e-12
                and isinstance(pw_prev["lhs"], fx.Node)
                and isinstance(pw_prev["rhs"], fx.Node)
            ):
                ls, _ = _node_tensor_meta(pw_prev["lhs"])
                rs, _ = _node_tensor_meta(pw_prev["rhs"])
                if ls == rinfo["shape"] and rs == rinfo["shape"]:
                    trial = gnodes | {x_node}
                    if not _would_create_cycle(trial, group_sets, node_to_gidx):
                        gnodes.add(x_node)
                        res_add_node = x_node
                        res_lhs = pw_prev["lhs"]
                        res_rhs = pw_prev["rhs"]
                        # Check whether any external consumer outside this reduction also uses `x_node`
                        save_residual = any(u not in gnodes for u in x_node.users)

        # Optional following linear pointwise epilogue chain
        ep_steps, out_node = _extract_epilogue_chain(
            rinfo["out_node"],
            rinfo["shape"],
            gnodes,
            claimed | (rms_reserved - core_set),
            group_sets,
            node_to_gidx,
            modules,
        )
        # Re-check save_residual after epilogue absorption (maybe epilogue consumed res_add_node too)
        if res_add_node is not None:
            save_residual = any(u not in gnodes for u in res_add_node.users)

        out_nodes = [out_node]
        if res_add_node is not None and save_residual:
            out_nodes.append(res_add_node)

        mod_names = [rinfo["module_name"]] if rinfo["module_name"] else []
        for st in ep_steps:
            mn = st["desc"].get("module_name")
            if mn:
                mod_names.append(mn)

        _register_group(
            {
                "pattern": "fused_rowwise_reduction",
                "reduction": rinfo,
                "residual_node": res_add_node,
                "residual_lhs": res_lhs,
                "residual_rhs": res_rhs,
                "save_residual": save_residual,
                "epilogue": ep_steps,
                "out_node": out_node,
                "out_nodes": out_nodes,
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 4: `fused_pointwise_dag` (arbitrary cycle-free DAGs of elementwise ops sharing output shape)
    pw_clusters: list[dict[str, Any]] = []
    pw_node_to_cid: dict[Any, int] = {}
    pw_descs: dict[Any, dict[str, Any]] = {}
    pw_edges: dict[Node, list[tuple[Node, str]]] = {}

    for node in compute_nodes:
        if node in claimed:
            continue
        pw = _classify_pointwise_node(node, modules)
        if pw is None:
            continue
        n_shape, _ = _node_tensor_meta(node)
        if n_shape is None:
            continue
        # Verify all tensor inputs are broadcast-compatible with n_shape
        in_nodes = _node_fx_inputs(node)
        edges: list[tuple[Node, str]] = []
        for inp in in_nodes:
            ish, _ = _node_tensor_meta(inp)
            broadcast: str | None = _broadcast_kind(ish, n_shape) if ish is not None else None
            if broadcast is None:
                break
            edges.append((inp, broadcast))
        if len(edges) != len(in_nodes):
            continue

        # Clusters only merge across equal output shapes, so classifications
        # remain valid when an edge becomes a boundary argument.
        pw_edges[node] = edges
        pw_descs[node] = pw
        # Find parent pointwise clusters with matching output shape
        parent_cids: list[int] = []
        for inp in in_nodes:
            cid = pw_node_to_cid.get(inp)
            if cid is not None and cid not in parent_cids and pw_clusters[cid]["shape"] == n_shape:
                parent_cids.append(cid)

        # Build snapshot of all groups (already-registered + active pw_clusters excluding parent_cids)
        merged_nodes: set[Any] = {node}
        for cid in parent_cids:
            merged_nodes.update(pw_clusters[cid]["nodes"])

        other_sets = list(group_sets)
        other_map = dict(node_to_gidx)
        for cid, cl in enumerate(pw_clusters):
            if cl["alive"] and cid not in parent_cids:
                gi = len(other_sets)
                other_sets.append(cl["nodes"])
                for m in cl["nodes"]:
                    other_map[m] = gi

        if parent_cids and not _would_create_cycle(merged_nodes, other_sets, other_map):
            keep_cid = parent_cids[0]
            pw_clusters[keep_cid]["nodes"] = merged_nodes
            for cid in parent_cids[1:]:
                pw_clusters[cid]["alive"] = False
            for m in merged_nodes:
                pw_node_to_cid[m] = keep_cid
        else:
            # Try merging with individual parent cluster if multi-parent merge had a cycle
            merged_one = False
            for cid in parent_cids:
                trial = pw_clusters[cid]["nodes"] | {node}
                o_sets = list(group_sets)
                o_map = dict(node_to_gidx)
                for ocid, cl in enumerate(pw_clusters):
                    if cl["alive"] and ocid != cid:
                        gi = len(o_sets)
                        o_sets.append(cl["nodes"])
                        for m in cl["nodes"]:
                            o_map[m] = gi
                if not _would_create_cycle(trial, o_sets, o_map):
                    pw_clusters[cid]["nodes"] = trial
                    pw_node_to_cid[node] = cid
                    merged_one = True
                    break
            if not merged_one:
                new_cid = len(pw_clusters)
                pw_clusters.append({"nodes": {node}, "shape": n_shape, "alive": True})
                pw_node_to_cid[node] = new_cid

    for cl in pw_clusters:
        if not cl["alive"]:
            continue
        gnodes = cl["nodes"]
        ordered = sorted(gnodes, key=lambda x: topo_idx[x])
        out_nodes = [n for n in ordered if any(u not in gnodes for u in n.users)]
        if not out_nodes:
            out_nodes = [ordered[-1]]
        ext_inputs: list[tuple[Any, str]] = []
        seen_ext: set[Any] = set()
        for n in ordered:
            for inp, broadcast in pw_edges[n]:
                if inp not in gnodes and inp not in seen_ext:
                    seen_ext.add(inp)
                    ext_inputs.append((inp, broadcast))
        mod_names = [pw_descs[n]["module_name"] for n in ordered if pw_descs[n].get("module_name")]
        _register_group(
            {
                "pattern": "fused_pointwise_dag",
                "shape": cl["shape"],
                "pw_descs": {n: pw_descs[n] for n in ordered},
                "ext_inputs": ext_inputs,
                "out_node": out_nodes[-1],
                "out_nodes": out_nodes,
                "module_names": mod_names,
            },
            gnodes,
        )

    # Pass 5: `unfused_fallback` for every remaining node
    for node in compute_nodes:
        if node in claimed:
            continue
        mod_names = [str(node.target)] if node.op == "call_module" else []
        _register_group(
            {
                "pattern": "unfused_fallback",
                "node": node,
                "is_view": _is_view_or_meta_node(node),
                "out_node": node,
                "out_nodes": [node],
                "module_names": mod_names,
            },
            {node},
        )

    # Kahn's topological sort over the group DAG (deterministic tie-break by earliest FX node index)
    n_g = len(groups)
    adj: list[set[int]] = [set() for _ in range(n_g)]
    indeg: list[int] = [0] * n_g
    for gi, g in enumerate(groups):
        for n in g["nodes"]:
            for u in n.users:
                ugi = node_to_gidx.get(u)
                if ugi is not None and ugi != gi and ugi not in adj[gi]:
                    adj[gi].add(ugi)
                    indeg[ugi] += 1

    min_topo = [min(topo_idx[n] for n in g["nodes"]) for g in groups]
    ready = sorted([i for i in range(n_g) if indeg[i] == 0], key=lambda i: min_topo[i])
    sorted_indices: list[int] = []
    while ready:
        cur_i = ready.pop(0)
        sorted_indices.append(cur_i)
        for nxt in adj[cur_i]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda i: min_topo[i])

    if len(sorted_indices) != n_g:
        raise RuntimeError("Internal FX graph partitioning error: cycle detected in group DAG")

    return [groups[i] for i in sorted_indices]
