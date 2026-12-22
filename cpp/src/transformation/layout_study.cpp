#include "proofline/transformation/layout_study.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::layouts {
namespace {
constexpr std::string_view row_major = "contiguous_rowmajor";
constexpr std::string_view channels_last = "channels_last_nhwc";

bool
irregular(std::string_view order) {
    return order == "transposed_colmajor"
           || order == "strided_noncontiguous"
           || order == "negative_stride_reversed";
}

const Operand&
source(const Node& node) {
    return node.name == "copy_" ? node.second : node.input;
}

std::optional<Cause>
copy_cause(const Node& node) {
    if (node.name != "clone"
        && node.name != "contiguous"
        && node.name != "copy_"
        && node.name != "_to_copy")
        return {};
    const Operand& in = source(node);
    const Operand& out = node.output;
    const bool same = in.shape && in.strides && in.shape == out.shape && in.strides == out.strides;
    if (node.name == "contiguous" && same && (in.order == row_major || in.order == channels_last))
        return {};
    if (node.name == "_to_copy" && in.element && out.element && in.element != out.element)
        return Cause::Conversion;
    if (node.name == "clone" && (same || !out.strides))
        return same ? Cause::ClonePreserved : Cause::CloneUnknown;
    if (!same
        && (irregular(in.order)
            || in.order == "broadcast_stride0"
            || (in.order == "strided_unit_inner" && out.order == row_major)))
        return Cause::Materialization;
    if (in.order == channels_last && out.order == row_major)
        return Cause::ChannelsFirst;
    return node.name == "clone" ? Cause::Clone : Cause::Copy;
}

struct Edges {
    Ids producers, consumers, source_users;
};

std::optional<Id>
source_parent(const Node& node) {
    const bool copy = node.name == "copy_";
    if (!copy && node.parents.size() != 1)
        return {};
    const std::size_t slot = copy ? 1 : 0;
    if (node.operands)
        return slot < node.operands->size() ? (*node.operands)[slot] : std::nullopt;
    // Legacy cost graphs only stored their ordered dependency list.
    if (slot < node.parents.size())
        return node.parents[slot];
    return {};
}

// Propagating NHWC can affect any connected rank-4 consumer. Claiming
// potential savings is stricter: every hop must preserve the same output
// shape through the actual source operand, never the destination of copy_.
struct Graph {
    std::unordered_map<Id, Edges> edges;

    explicit Graph(std::span<const Node> nodes) {
        std::unordered_map<Id, const Node*> by_id;
        by_id.reserve(nodes.size());
        edges.reserve(nodes.size());
        for (const Node& n : nodes) {
            by_id[n.id] = &n;
            edges.try_emplace(n.id);
        }
        for (const Node& n : nodes) {
            const Operand& result = n.output.shape ? n.output : n.input;
            const bool traversable = n.kind != "gemm" && result.rank == 4;
            const std::optional<Id> origin = source_parent(n);
            const bool preserves =
                traversable && n.output.shape && source(n).shape == n.output.shape;
            for (const Id parent : n.parents) {
                const auto it = by_id.find(parent);
                if (it == by_id.end())
                    continue;
                edges.at(n.id).producers.push_back(parent);
                Edges& paths = edges.at(parent);
                paths.consumers.push_back(n.id);
                if (preserves && it->second->output.shape == n.output.shape && parent == origin)
                    paths.source_users.push_back(n.id);
            }
            if (traversable)
                spatial.insert(n.id);
        }
    }

    std::unordered_set<Id> spatial;

    std::unordered_set<Id>
    descendants(const Ids& origins, bool source_only) const {
        std::unordered_set<Id> seen(origins.begin(), origins.end());
        Ids queue = origins;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            const Edges& outgoing = edges.at(queue[i]);
            for (Id next : source_only ? outgoing.source_users : outgoing.consumers)
                if (spatial.contains(next) && seen.insert(next).second)
                    queue.push_back(next);
        }
        return seen;
    }
};

void
credit(Candidates& estimates, const Transfer& transfer) {
    estimates.copies.push_back(transfer.id);
    estimates.bytes += transfer.bytes;
    estimates.microseconds += transfer.microseconds;
}

} // namespace

Operand
Views::describe(const layout::View& view) {
    const auto key = [this](
                         const std::optional<std::vector<std::int64_t>>& values
                     ) -> std::optional<std::size_t> {
        if (!values)
            return {};
        return keys_.try_emplace(*values, keys_.size()).first->second;
    };
    return {
        key(view.shape),
        key(view.strides),
        view.shape ? view.shape->size() : 0,
        std::string(layout::classify(view)),
        view.element
    };
}

Access
inspect(const layout::View& view, const Operand& input, const Target& target) {
    Access result;
    if (!view.shape
        || !view.strides
        || !view.element
        || *view.element <= 0
        || view.shape->empty()
        || view.strides->size() != view.shape->size()
        || std::ranges::any_of(*view.shape, [](auto n) { return n <= 0; }))
        return result;
    const auto& shape = *view.shape;
    result.axis = shape.size() == 4 && input.order == channels_last ? 1 : shape.size() - 1;
    result.vector = layout::alignment(view, result.axis, target.max_vector);
    if (input.order == row_major
        && shape.size() == 4
        && shape[1] >= 8
        && shape[2] > 15 / shape[3]) {
        result.spatial = true;
        result.current = layout::footprint(view, 1, target.warp, target.sector);
        result.channels_last = layout::footprint(view, 1, target.warp, target.sector, true);
    } else if (irregular(input.order)) {
        result.current = layout::footprint(view, result.axis, target.warp, target.sector);
    }
    return result;
}

Study
analyze(std::span<const Node> nodes, const Target& target) {
    Study result;
    const Graph graph(nodes);
    Ids conv, norms;
    ChannelsLast plan;
    std::vector<const Node*> attention;
    std::unordered_map<Id, std::pair<std::size_t, std::size_t>> materialized;
    for (const Node& n : nodes) {
        const Access& access = n.access;
        const bool large = n.traffic >= target.minimum_operand_bytes;
        const Edges& edges = graph.edges.at(n.id);
        if (const auto cause = copy_cause(n)) {
            const double us = n.traffic / std::max(1., target.bandwidth) * 1e6 + target.launch_us;
            if (*cause == Cause::Materialization && n.output.rank == 4 && n.output.shape)
                materialized[n.id] = {*n.output.shape, result.transfers.size()};
            result.transfers.push_back(
                {n.id,
                 *cause,
                 source(n).order,
                 n.output.order,
                 n.traffic,
                 us,
                 edges.producers,
                 edges.consumers}
            );
            result.copy_bytes += n.traffic;
            result.copy_us += us;
        } else if (n.name == "masked_fill")
            result.risks.push_back({n.id, edges.producers, edges.consumers});

        if (large
            && access.vector
            && n.input.element
            && access.vector->width
                   < std::min(target.max_vector, std::max(Bytes{4}, Bytes(*n.input.element) * 2))) {
            result.alignment.push_back({n.id, access.axis, n.input.order, *access.vector});
            if (access.vector->padding)
                result.padding.push_back(result.alignment.size() - 1);
        }
        const bool norm = access.spatial && n.name.find("norm") != std::string::npos;
        if (norm)
            norms.push_back(n.id);
        if (access.spatial && n.kind == "conv") {
            conv.push_back(n.id);
            if (n.groups == 1 && n.depthwise == false) {
                ++plan.dense;
                if (plan.activation_bytes && n.input_bytes && n.output_bytes)
                    *plan.activation_bytes += *n.input_bytes + *n.output_bytes;
                else
                    plan.activation_bytes.reset();
            }
        }
        if (n.kind == "sdpa" && n.bhsd)
            attention.push_back(&n);

        // Historical policy compares the reported two-decimal amplification.
        if (access.current
            && (norm || (!access.spatial && large))
            && decimal::round_scaled(access.current->amplification, 100.) >= target.amplification)
            result.hotspots.push_back({n.id, n.input.order, *access.current, access.channels_last});
    }
    if (!conv.empty()) {
        const auto connected = graph.descendants(conv, false);
        const auto lineage = graph.descendants(conv, true);
        plan.affected = conv.size() + std::ranges::count_if(norms, [&](Id id) {
                            return connected.contains(id);
                        });
        for (const Transfer& item : result.transfers)
            if ((item.cause == Cause::Materialization || item.cause == Cause::ChannelsFirst)
                && lineage.contains(item.id))
                credit(plan.savings, item);
        result.channels_last = std::move(plan);
    }
    std::set<Id> verified, unknown;
    for (const Node* n : attention) {
        if (n->input.rank != 4)
            continue;
        for (Id id : n->parents) {
            const auto it = materialized.find(id);
            if (it == materialized.end() || n->input.shape != it->second.first)
                continue;
            if (std::ranges::find(n->qkv, id) != n->qkv.end())
                verified.insert(id);
            else
                unknown.insert(id);
        }
    }
    if (!verified.empty() || !unknown.empty()) {
        Attention& proposal = result.attention.emplace();
        proposal.affected = attention.size();
        for (Id id : verified) {
            unknown.erase(id);
            credit(proposal.savings, result.transfers.at(materialized.at(id).second));
        }
        proposal.unverified.assign(unknown.begin(), unknown.end());
    }
    return result;
}
} // namespace proofline::transformation::layouts
