#include <algorithm>
#include <bit>
#include <cmath>
#include <proofline/decimal.hpp>
#include <proofline/fleet.hpp>
#include <stdexcept>

namespace proofline::fleet {

Link
Network::effective_leaf(double load) const {
    return {
        leaf.bandwidth * std::max(bandwidth_floor, 1 - leaf_penalty * congestion * load),
        leaf.latency,
        leaf.barrier
    };
}

Link
Network::effective_spine(double load) const {
    const double latency = 1
                           + (oversubscription - 1) * spine_latency_weight
                           + congestion * congestion_latency_weight * load;
    return {
        spine.bandwidth
            / oversubscription
            * ecmp
            * std::max(bandwidth_floor, 1 - congestion * load),
        spine.latency * latency,
        spine.barrier
    };
}

namespace {
int
hops(Count participants) {
    return static_cast<int>(std::bit_width(static_cast<std::uint64_t>(participants - 1)));
}

Transfer
transfer(double setup, double bytes, const Link& link) {
    return {setup, bytes / (link.bandwidth * 1000.0), bytes};
}

Transfer
ring_tree(Operation op, double payload, Count k, const Link& link, bool multicast) {
    if (k <= 1)
        return {};
    const double part = static_cast<double>(k - 1) / k * payload;
    const double step = 0.5 * link.latency + link.barrier;
    if (op != Operation::reduce)
        return transfer(hops(k) * step, part, link);
    if (multicast)
        return transfer(link.latency + link.barrier, payload, link);
    const Transfer ring = transfer(2.0 * (k - 1) * step, 2 * part, link);
    const Transfer tree = transfer(2.0 * hops(k) * step, 2 * payload, link);
    return ring.duration() <= tree.duration() ? ring : tree;
}
} // namespace

Collective
collective(
    const Network& network,
    Operation op,
    double bytes,
    Count ranks,
    Count stride,
    double skew,
    double share,
    double load,
    bool symmetric,
    bool overlap
) {
    if (stride <= 0 || ranks <= 0 || !(share > 0))
        throw std::invalid_argument(
            "collective: rank stride, count and bandwidth share must be positive"
        );
    if (ranks == 1 || bytes <= 0)
        return {};
    const Count leaf_size = std::max(network.scale_up_size, network.leaf_size);
    const Count group = std::min(ranks, std::max<Count>(1, network.scale_up_size / stride));
    const Count local = std::min(ranks, std::max(group, leaf_size / stride));
    const Count domains = (local - 1) / group + 1;
    const Count leaves = (ranks - 1) / local + 1;
    Collective result{};
    result.local_ranks = group;
    result.leaf_ranks = local;
    result.leaves = leaves;

    const Link& su = network.scale_up;
    Link leaf = network.effective_leaf(load);
    Link spine = network.effective_spine(load);
    leaf.bandwidth *= share;
    spine.bandwidth *= share;
    if (op == Operation::send) {
        if (stride < network.scale_up_size)
            result.local = transfer(su.latency, bytes, su);
        else if (stride < leaf_size)
            result.leaf = transfer(leaf.latency, bytes, leaf);
        else
            result.spine = transfer(spine.latency, bytes, spine);
    } else if (op == Operation::exchange) {
        // The three disjoint destination sets partition the same skewed payload.
        double remaining = static_cast<double>(ranks - 1) * bytes;
        const auto exchange = [&](Count destinations, const Link& link, double setup) {
            if (destinations == 0)
                return Transfer{};
            const double fraction = static_cast<double>(destinations) / ranks;
            const double volume = std::min(remaining, skew * fraction * bytes);
            remaining = std::max(0.0, remaining - volume);
            return transfer(setup, volume, link);
        };
        const auto startup = [&](const Link& link, Count groups) {
            return link.latency * (1 + network.hop_penalty * std::max(0, hops(groups) - 1));
        };
        result.local =
            exchange(group - 1, su, su.latency + (symmetric && network.symmetric ? 0 : su.barrier));
        result.leaf = exchange(local - group, leaf, startup(leaf, domains));
        result.spine = exchange(ranks - local, spine, startup(spine, leaves));
    } else {
        const double rail_bytes = bytes / group;
        result.local =
            ring_tree(op, bytes, group, su, network.multicast && (symmetric || network.symmetric));
        result.leaf = ring_tree(op, rail_bytes, domains, leaf, network.sharp);
        result.spine = ring_tree(
            op,
            rail_bytes,
            leaves,
            spine,
            network.sharp && network.oversubscription <= network.sharp_limit
        );
    }
    const double a = result.local.duration(), b = result.leaf.duration() + result.spine.duration();
    result.duration_us = op == Operation::exchange && overlap
                             ? std::max(a, b) + network.overlap_residual * std::min(a, b)
                             : a + b;
    result.sms = b > 0 ? network.remote_sms : network.local_sms;
    return result;
}
} // namespace proofline::fleet
