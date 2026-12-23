#include "proofline/distributed.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace proofline::distributed {
namespace {
Count
ceil_div(Count n, Count d) {
    return n / d + (n % d != 0);
}

Transfer
tier(
    Operation op,
    double message,
    Count ranks,
    double gbs,
    double alpha_us,
    double barrier_us,
    bool symmetric,
    bool shared,
    bool switched,
    bool multicast,
    double skew
) {
    if (ranks <= 1 || message <= 0)
        return {};
    const double hops = std::bit_width(ranks - 1);
    const double peers = static_cast<double>(ranks - 1);
    const double part = peers / static_cast<double>(ranks) * message;
    double bytes = part;
    switch (op) {
    case Operation::reduce:
        bytes = 2 * part;
        break;
    case Operation::exchange:
        bytes = skew * part;
        break;
    case Operation::send:
        bytes = message;
        break;
    case Operation::partition:
        break;
    }
    const double rate = gbs * 1000;
    if (symmetric) {
        if (shared && multicast && op == Operation::reduce)
            bytes = message;
        if (shared && op == Operation::exchange)
            bytes = std::min(peers * message, bytes);
        return {alpha_us * (shared && switched ? 1 : hops), bytes / rate, bytes};
    }
    const double step = 0.5 * alpha_us + barrier_us;
    if (op == Operation::reduce) {
        const Transfer ring{2 * peers * step, bytes / rate, bytes};
        const Transfer tree{2 * hops * step, 2 * message / rate, 2 * message};
        return ring.latency_us + ring.bandwidth_us <= tree.latency_us + tree.bandwidth_us ? ring
                                                                                          : tree;
    }
    return {(op == Operation::send ? 1 : hops) * step, bytes / rate, bytes};
}
} // namespace

Transfer
collective(
    Operation op,
    double message,
    Count ranks,
    const Fabric& fabric,
    bool symmetric,
    double skew
) {
    if (!fabric.per_node || !(fabric.local_gbs > 0) || !(fabric.uplink_gbs > 0))
        throw std::invalid_argument("fabric requires positive node size and bandwidths");
    if (ranks <= 1 || message <= 0)
        return {};
    skew = std::max(skew, 1.0);
    const Count local = std::min(ranks, fabric.per_node);
    const Count nodes = ceil_div(ranks, local);
    const double local_message =
        op == Operation::exchange
            ? message * static_cast<double>(local) / static_cast<double>(ranks)
            : message;
    Transfer cost = tier(
        op,
        local_message,
        local,
        fabric.local_gbs,
        fabric.local_us,
        fabric.barrier_us,
        symmetric,
        fabric.symmetric_memory,
        fabric.switched,
        fabric.multicast,
        skew
    );
    if (nodes == 1)
        return cost;
    const Transfer remote = tier(
        op,
        message,
        op == Operation::send ? 2 : nodes,
        fabric.uplink_gbs,
        fabric.uplink_us,
        fabric.barrier_us,
        symmetric,
        false,
        false,
        false,
        skew
    );
    if (op == Operation::send)
        return remote;
    cost.latency_us += remote.latency_us;
    if (op == Operation::exchange) {
        double remote_bytes =
            skew * static_cast<double>(ranks - local) / static_cast<double>(ranks) * message;
        if (symmetric && fabric.symmetric_memory)
            remote_bytes = std::min(
                remote_bytes,
                std::max(0., static_cast<double>(ranks - 1) * message - cost.bytes)
            );
        cost.bandwidth_us += remote_bytes / (fabric.uplink_gbs * 1000);
        cost.bytes += remote_bytes;
    } else {
        // Remote reduction or gather is striped across the node's local rails.
        cost.bandwidth_us += remote.bandwidth_us / static_cast<double>(local);
        cost.bytes += remote.bytes / static_cast<double>(local);
    }
    return cost;
}

std::vector<Count>
divisors(Count n) {
    std::vector<Count> result;
    for (Count i = 1; i <= n / i; ++i)
        if (n % i == 0)
            result.push_back(i);
    for (std::size_t i = result.size(); i > 0; --i) {
        const Count other = n / result[i - 1];
        if (other != result[i - 1])
            result.push_back(other);
    }
    return result;
}

std::vector<Layout>
layouts(
    Count world,
    Count batch,
    Count blocks,
    Count query_heads,
    Count kv_heads,
    Count experts,
    bool context_parallel
) {
    std::vector<Layout> result;
    for (const Count tp : divisors(world)) {
        if (query_heads % tp || (kv_heads && std::max(tp, kv_heads) % std::min(tp, kv_heads)))
            continue;
        for (const Count pp : divisors(world / tp)) {
            if (pp > blocks)
                break;
            const Count ranks = world / (tp * pp);
            for (const Count cp : divisors(context_parallel ? ranks : 1)) {
                const Count dp = ranks / cp;
                if (dp > batch)
                    continue;
                const auto micros = divisors(pp > 1 ? ceil_div(batch, dp) : 1);
                for (const Count ep : divisors(experts ? std::gcd(world / pp, experts) : 1))
                    for (const Count micro : micros)
                        result.push_back({dp, tp, pp, cp, ep, micro});
            }
        }
    }
    return result;
}

Partition
partition(const Module& m, const Placement& plan) {
    if (!plan.dp
        || !plan.tp
        || !plan.pp
        || !plan.cp
        || !plan.microbatches
        || !plan.weight_shards
        || !plan.gradient_shards
        || !plan.optimizer_shards
        || !(plan.shardable_fraction >= 0 && plan.shardable_fraction <= 1))
        throw std::invalid_argument("invalid module placement");
    const double dp = static_cast<double>(plan.dp);
    const double tp = static_cast<double>(plan.tp);
    const double pp = static_cast<double>(plan.pp);
    const double cp = static_cast<double>(plan.cp);
    const double micro = static_cast<double>(plan.microbatches);
    const double optimizer_divisor = tp * pp * static_cast<double>(plan.optimizer_shards);
    const double inflight = plan.training ? std::min(pp, micro) : 1;
    const double act_share = 1 - plan.shardable_fraction + plan.shardable_fraction / tp;
    // The local rank already owns one shard of each gathered parameter unit.
    const double gathered = plan.weight_shards > 1 ? ((dp - 1) / dp) * m.gather_unit / tp : 0;
    const double storage = (m.weights / static_cast<double>(plan.weight_shards)
                            + m.gradients / static_cast<double>(plan.gradient_shards)
                            + m.optimizer_bytes / static_cast<double>(plan.optimizer_shards)
                            + m.buffers)
                               / (tp * pp)
                           + gathered;
    // CP shards token traffic; weights remain local to each context rank.
    const double weight_io = std::min(m.traffic, m.weights * (plan.training ? 2 : 1));
    const double activation_io = m.traffic - weight_io;
    const double traffic = (weight_io + activation_io * act_share / cp) * micro / pp
                           - weight_io * micro / pp * (1 - 1 / tp)
                           + m.optimizer_traffic / optimizer_divisor;
    return {
        storage,
        m.activations * act_share * inflight / (pp * cp),
        traffic,
        m.work * micro / (tp * pp * cp),
        m.optimizer_work / optimizer_divisor,
        m.work * dp * micro,
        (weight_io + activation_io * dp) * micro + m.optimizer_traffic,
        m.optimizer_work
    };
}

Step
price(
    const Partition& rank,
    const Placement& plan,
    double matrix_rate,
    double alu_rate,
    double available_share,
    double bandwidth,
    double communication_bytes,
    double hidden_us,
    double exposed_us
) {
    if (!plan.pp
        || !plan.microbatches
        || !(matrix_rate > 0)
        || !(alu_rate > 0)
        || !(available_share > 0)
        || !(bandwidth > 0))
        throw std::invalid_argument("invalid pipeline capacity");
    const double compute = rank.model_work / (matrix_rate * available_share)
                           + rank.optimizer_work / (alu_rate * available_share);
    const double hbm = (rank.traffic + communication_bytes) / bandwidth;
    const double busy = std::max({compute, hbm, hidden_us});
    const double bubbles = static_cast<double>(plan.pp - 1);
    const double micro = static_cast<double>(plan.microbatches);
    const double elapsed = (busy + exposed_us) * (micro + bubbles) / micro;
    const double solo = std::max(
        rank.solo_work / matrix_rate + rank.solo_optimizer_work / alu_rate,
        rank.solo_traffic / bandwidth
    );
    return {compute, hbm, busy, bubbles / (micro + bubbles), elapsed, solo};
}

Trajectory
trajectory(
    const Wave& wave,
    const Capacity& capacity,
    const Communication& comm,
    Count first_context,
    Count count
) {
    if (!wave.kv_shards
        || !wave.index_stride
        || !capacity.microbatches
        || !capacity.stages
        || !(capacity.available_fraction > 0)
        || !(capacity.matrix_per_us > 0)
        || !(capacity.elements_per_us > 0)
        || !(capacity.bytes_per_us > 0)
        || count > std::numeric_limits<Count>::max() - first_context)
        throw std::invalid_argument("invalid wave capacity or context range");
    const double micro = static_cast<double>(capacity.microbatches);
    const double bubbles = static_cast<double>(capacity.stages - 1);
    Trajectory result{};
    double fixed_hidden = 0;
    for (const auto& item : comm.hidden)
        fixed_hidden += item.second;
    double fixed_exposed = 0;
    double pipeline = 0;
    double tensor = 0;
    double expert = 0;
    for (const auto& [axis, time] : comm.exposed) {
        if (axis == "pp")
            pipeline = time;
        else if (axis == "tp")
            tensor = time;
        else {
            fixed_exposed += time;
            if (axis == "ep")
                expert = time;
        }
    }
    // Report the slowest token; defer label allocation until the entire sweep is complete.
    double slowest = -1;
    double peak_compute = 0;
    double peak_hbm = 0;
    double peak_hidden_tp = 0;
    double peak_bubble = 0;
    for (Count context = first_context; context < first_context + count; ++context) {
        const Count attend = wave.row_budget ? std::min(wave.row_budget, context) : context;
        const double rows = static_cast<double>(attend);
        const double work = wave.work + wave.work_per_row * rows;
        const double elements = wave.element_work + wave.element_per_row * rows;
        const double compute =
            std::max(work / capacity.matrix_per_us, elements / capacity.elements_per_us)
            * micro
            / capacity.available_fraction;
        const double kv_rows = std::ceil(
            (rows + (wave.row_budget ? static_cast<double>(context / wave.index_stride) : 0.0))
            / static_cast<double>(wave.kv_shards)
        );
        const double hbm = ((wave.bytes + wave.bytes_per_kv_row * kv_rows) * micro + comm.bytes)
                           / capacity.bytes_per_us;
        // The only variable overlap is the TP bandwidth hidden behind that token's work.
        double hidden_tp = 0;
        const double window = work * micro / capacity.matrix_per_us;
        for (const auto& [cap, share] : comm.tp_windows)
            hidden_tp += std::min(cap, window * share);
        const double hidden = hidden_tp + fixed_hidden;
        const double exposed = fixed_exposed + (tensor - hidden_tp);
        result.tensor_us += tensor - hidden_tp;
        result.expert_us += expert;
        const double active = std::max({compute, hbm, capacity.serial_us, hidden});
        const double bubble = (active + exposed) * bubbles / micro;
        const double elapsed = active + exposed + bubble + pipeline;
        result.elapsed_us += elapsed;
        result.exposed_us += exposed + pipeline;
        if (elapsed <= slowest)
            continue;
        slowest = elapsed;
        peak_compute = compute;
        peak_hbm = hbm;
        peak_hidden_tp = hidden_tp;
        peak_bubble = bubble;
    }
    if (count) {
        double max_time = peak_compute;
        result.bottleneck = "compute";
        auto consider = [&](double value, const std::string& label) {
            if (value > max_time) {
                max_time = value;
                result.bottleneck = label;
            }
        };
        consider(peak_hbm, "hbm_memory");
        consider(capacity.serial_us, "serial");
        consider(peak_hidden_tp, "overlapped_tp_comm");
        for (const auto& [axis, time] : comm.hidden)
            if (time > max_time)
                consider(time, "overlapped_" + axis + "_comm");
        for (const auto& [axis, time] : comm.exposed)
            if (time > max_time)
                consider(axis == "tp" ? time - peak_hidden_tp : time, "exposed_" + axis + "_comm");
        consider(peak_bubble, "pipeline_bubble");
    }
    return result;
}
} // namespace proofline::distributed
